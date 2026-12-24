from __future__ import annotations

import logging
import os
import signal
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
TZ = ZoneInfo("Asia/Kuala_Lumpur")
DB_PATH = Path(os.getenv("TRANSIT_DB_PATH", str(ROOT / "data" / "transit_reliant.db"))).expanduser()
PYTHON = sys.executable
STATIC_TIME = os.getenv("STATIC_REFRESH_TIME", "04:00")
WEATHER_TIME = os.getenv("WEATHER_REFRESH_TIME", "04:30")
LIVE_WEATHER_INTERVAL_SECONDS = max(300, int(os.getenv("LIVE_WEATHER_INTERVAL_SECONDS", "900")))
POLL_SECONDS = max(5, int(os.getenv("LIVE_SERVICE_POLL_SECONDS", "10")))
FORECAST_TIMEOUT = max(60, int(os.getenv("FORECAST_TIMEOUT_SECONDS", "300")))
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=os.getenv("LIVE_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_DIR / "live_supervisor.log", encoding="utf-8")],
)
log = logging.getLogger("transreliant_supervisor")
STOP = False


def request_stop(_sig=None, _frame=None):
    global STOP
    STOP = True


for _sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(_sig, request_stop)


def run_script(path: Path, *args: str, timeout: int = 300) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["TRANSIT_DB_PATH"] = str(DB_PATH)
    # Scripts under src/ import the shared database.py from the project root.
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
    cmd = [PYTHON, str(path), *args]
    log.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True, timeout=timeout)
    if result.stdout.strip():
        for line in result.stdout.strip().splitlines():
            log.info("[%s] %s", path.name, line)
    if result.stderr.strip():
        for line in result.stderr.strip().splitlines():
            log.warning("[%s] %s", path.name, line)
    if result.returncode:
        raise RuntimeError(f"{path.name} exited with code {result.returncode}")
    return result


def latest_static_local_date() -> str | None:
    if not DB_PATH.exists():
        return None
    with sqlite3.connect(DB_PATH, timeout=20) as conn:
        row = conn.execute("SELECT downloaded_at_utc FROM static_feed_versions ORDER BY version_id DESC LIMIT 1").fetchone()
    if not row or not row[0]:
        return None
    try:
        stamp = datetime.fromisoformat(str(row[0]).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=ZoneInfo("UTC"))
        return stamp.astimezone(TZ).date().isoformat()
    except ValueError:
        return None


def next_refresh(now: datetime, schedule_time: str = STATIC_TIME) -> datetime:
    hh, mm = map(int, schedule_time.split(":"))
    target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return target if target > now else target + timedelta(days=1)


def refresh_static_if_due(force_if_not_today: bool = False) -> bool:
    today = datetime.now(TZ).date().isoformat()
    last = latest_static_local_date()
    if not force_if_not_today and last == today:
        return False
    with sqlite3.connect(DB_PATH, timeout=20) as conn:
        before = int(conn.execute("SELECT COALESCE(MAX(version_id), 0) FROM static_feed_versions").fetchone()[0])
    log.info("Starting daily static GTFS refresh (latest imported KL date=%s; today=%s)", last, today)
    run_script(ROOT / "src" / "data_collection" / "static_downloader.py", timeout=180)
    with sqlite3.connect(DB_PATH, timeout=20) as conn:
        after = int(conn.execute("SELECT COALESCE(MAX(version_id), 0) FROM static_feed_versions").fetchone()[0])
        t410_rows = int(conn.execute("SELECT COUNT(*) FROM static_routes WHERE route_id='30000040'").fetchone()[0])
    if not t410_rows:
        raise RuntimeError("Static downloader succeeded but no imported T410 route_id=30000040 exists.")
    imported_new_snapshot = after > before
    if imported_new_snapshot:
        log.info("A new static GTFS snapshot was imported (version_id=%d); matcher schedule must reload", after)
    else:
        log.info("Static GTFS checksum unchanged; archived download retained and existing database snapshot remains active")
    return imported_new_snapshot



def collect_historical_weather() -> None:
    weather_script = ROOT / "src" / "data_collection" / "weather_collection.py"
    log.info("Starting scheduled historical weather collection")
    run_script(weather_script, timeout=300)


def collect_live_weather() -> None:
    weather_script = ROOT / "src" / "data_collection" / "weather_live_collector.py"
    log.info("Starting live hourly weather refresh")
    run_script(weather_script, timeout=120)



def start_worker(name: str, script: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env["TRANSIT_DB_PATH"] = str(DB_PATH)
    log_path = LOG_DIR / f"{name}.log"
    handle = open(log_path, "a", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PYTHON, str(script)], cwd=ROOT, env=env,
                            stdout=handle, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    # Keep the handle attached to the process object for its lifetime.
    proc._transreliant_log_handle = handle  # type: ignore[attr-defined]
    log.info("Started %s worker pid=%s; log=%s", name, proc.pid, log_path)
    return proc


def stop_worker(name: str, proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        log.info("Stopping %s worker pid=%s", name, proc.pid)
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    handle = getattr(proc, "_transreliant_log_handle", None)
    if handle:
        handle.close()


def latest_operational_source() -> tuple[int, str] | None:
    with sqlite3.connect(DB_PATH, timeout=20) as conn:
        row = conn.execute("""
            SELECT source_observation_id, collection_date
            FROM operational_stop_observations
            WHERE source_observation_id IS NOT NULL
            ORDER BY operational_id DESC LIMIT 1
        """).fetchone()
    return (int(row[0]), str(row[1])) if row else None


def latest_forecast_source() -> int:
    with sqlite3.connect(DB_PATH, timeout=20) as conn:
        row = conn.execute("""
            SELECT COALESCE(MAX(origin_observation_id), 0)
            FROM forecasts WHERE route_id='T410' AND forecast_type='recursive_live' AND status='completed'
        """).fetchone()
    return int(row[0] or 0)


def generate_forecast_and_risk(service_date: str) -> None:
    # Existing production engine: same model, features, recursion, and persistence rules.
    run_script(ROOT / "src" / "prediction" / "prediction_engine.py",
               "--recursive", "--save", timeout=FORECAST_TIMEOUT)
    # Existing transfer-risk calculator: same empirical residual pool, support rules,
    # walking assumptions, nominal frequency-derived MRT departures and intervals.
    run_script(ROOT / "src" / "transfer_risk" / "transfer_risk_calculator.py",
               "--date", service_date, timeout=FORECAST_TIMEOUT)


def main() -> int:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}. Run this from the extracted project with data/transit_reliant.db present.")
    log.info("TransReliant live system starting | root=%s | db=%s | python=%s", ROOT, DB_PATH, PYTHON)
    log.info("Static refresh schedule: %s Asia/Kuala_Lumpur; historical weather schedule: %s Asia/Kuala_Lumpur; live weather interval: %ss", STATIC_TIME, WEATHER_TIME, LIVE_WEATHER_INTERVAL_SECONDS)
    log.info("Collector interval from COLLECT_INTERVAL (default 30s); matcher interval 2s")

    # Ensure static GTFS is refreshed before the matcher loads its immutable in-memory schedule.
    try:
        refresh_static_if_due(force_if_not_today=True)
    except Exception:
        log.exception("Initial static refresh failed; attempting to continue with the last imported T410 snapshot")
        with sqlite3.connect(DB_PATH) as conn:
            count = conn.execute("SELECT COUNT(*) FROM static_routes WHERE route_id='30000040'").fetchone()[0]
        if not count:
            raise RuntimeError("No imported T410 static snapshot is available; cannot start the live matcher.")

    # Populate both weather sources at startup. Failures are non-fatal; later
    # scheduled refreshes retry without interrupting GPS collection/prediction.
    try:
        collect_live_weather()
    except Exception:
        log.exception("Startup live weather collection failed; model imputation may be used until next refresh")
    try:
        collect_historical_weather()
    except Exception:
        log.exception("Startup historical weather collection failed; live services will continue")

    collector_script = ROOT / "src" / "data_collection" / "collector.py"
    matcher_script = ROOT / "src" / "data_collection" / "gps_matcher_live.py"
    collector = start_worker("collector", collector_script)
    matcher = start_worker("gps_matcher_live", matcher_script)
    last_forecast_attempt_source = latest_forecast_source()
    last_failed_source = 0
    next_static = next_refresh(datetime.now(TZ) + timedelta(days=1))
    next_weather = next_refresh(datetime.now(TZ), WEATHER_TIME)
    next_live_weather = time.monotonic() + LIVE_WEATHER_INTERVAL_SECONDS
    next_worker_restart_check = time.monotonic()

    try:
        while not STOP:
            now = datetime.now(TZ)
            if time.monotonic() >= next_live_weather:
                try:
                    collect_live_weather()
                except Exception:
                    log.exception("Live weather refresh failed; retaining last stored weather and retrying next interval")
                next_live_weather = time.monotonic() + LIVE_WEATHER_INTERVAL_SECONDS

            if now >= next_weather:
                try:
                    collect_historical_weather()
                except Exception:
                    log.exception("Scheduled historical weather collection failed; will retry at the next scheduled run")
                next_weather = next_refresh(datetime.now(TZ), WEATHER_TIME)

            if now >= next_static:
                try:
                    imported_new_snapshot = refresh_static_if_due(force_if_not_today=True)
                    if imported_new_snapshot:
                        stop_worker("gps_matcher_live", matcher)
                        matcher = start_worker("gps_matcher_live", matcher_script)
                except Exception:
                    log.exception("Daily static refresh failed; keeping the previously loaded matcher schedule")
                next_static = next_refresh(datetime.now(TZ))

            # Restart crashed workers without stopping the other worker.
            if time.monotonic() >= next_worker_restart_check:
                if collector.poll() is not None:
                    log.error("Collector exited with code %s; restarting in 5 seconds", collector.returncode)
                    stop_worker("collector", collector)
                    time.sleep(5)
                    collector = start_worker("collector", collector_script)
                if matcher.poll() is not None:
                    log.error("Live matcher exited with code %s; restarting in 5 seconds", matcher.returncode)
                    stop_worker("gps_matcher_live", matcher)
                    time.sleep(5)
                    matcher = start_worker("gps_matcher_live", matcher_script)
                next_worker_restart_check = time.monotonic() + 10

            # Forecast only after a newly matched operational observation exists.
            try:
                source = latest_operational_source()
                if source:
                    observation_id, service_date = source
                    persisted_through = latest_forecast_source()
                    if observation_id > persisted_through and observation_id != last_failed_source:
                        log.info("New matched T410 observation %s detected; generating rolling-origin recursive forecast", observation_id)
                        try:
                            generate_forecast_and_risk(service_date)
                            last_forecast_attempt_source = max(last_forecast_attempt_source, observation_id)
                            last_failed_source = 0
                        except Exception:
                            last_failed_source = observation_id
                            log.exception("Forecast/risk cycle failed for source observation %s; will retry after a newer match", observation_id)
            except sqlite3.OperationalError:
                log.exception("Could not inspect live pipeline state; retrying")
            time.sleep(POLL_SECONDS)
    finally:
        stop_worker("gps_matcher_live", matcher)
        stop_worker("collector", collector)
        log.info("TransReliant live system stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
