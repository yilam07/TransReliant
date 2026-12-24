from __future__ import annotations
import argparse, json, uuid
from datetime import datetime, timezone
from pathlib import Path
import sys
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from database import TransitDatabase, utc_now  # noqa: E402

API_URL = "https://api.open-meteo.com/v1/forecast"
LATITUDE, LONGITUDE = 3.1390, 101.6869
LOCATION_KEY = "T410_KL_REFERENCE"
TIMEZONE_NAME = "Asia/Kuala_Lumpur"
SOURCE_NAME = "open_meteo_forecast"


def classify_weather(code):
    if pd.isna(code): return "Unknown"
    code = int(code)
    if code in (0, 1, 2, 3): return "Clear/Cloudy"
    if code in (51, 53, 55): return "Drizzle"
    if code in (61, 63, 65): return "Rain"
    return "Other"


def fetch_live_hourly() -> pd.DataFrame:
    params = {
        "latitude": LATITUDE, "longitude": LONGITUDE,
        "hourly": "precipitation,rain,weather_code",
        "past_days": 1, "forecast_days": 2,
        "timezone": TIMEZONE_NAME,
    }
    response = requests.get(API_URL, params=params, timeout=(10, 45))
    response.raise_for_status()
    hourly = response.json().get("hourly")
    if not hourly or "time" not in hourly:
        raise RuntimeError("Open-Meteo response did not contain hourly weather data")
    frame = pd.DataFrame(hourly)
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    frame = frame.dropna(subset=["time"]).copy()
    frame["observed_at_local"] = frame["time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    for col in ("precipitation", "rain", "weather_code"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["weather_category"] = frame["weather_code"].apply(classify_weather)
    return frame[["observed_at_local", "precipitation", "rain", "weather_code", "weather_category"]]


def collect_live_weather(db: TransitDatabase) -> dict:
    run_id = "weather_live_" + uuid.uuid4().hex[:12]
    now_local = pd.Timestamp.now(tz=TIMEZONE_NAME).tz_localize(None)
    today = now_local.strftime("%Y-%m-%d")
    started = utc_now()
    with db.connection() as conn:
        conn.execute("""INSERT INTO weather_collection_runs
            (weather_run_id, source, started_at_utc, start_date, end_date, status, metadata_json)
            VALUES (?, ?, ?, ?, ?, 'running', ?)""",
            (run_id, SOURCE_NAME, started, today, (now_local + pd.Timedelta(days=2)).strftime("%Y-%m-%d"),
             json.dumps({"latitude": LATITUDE, "longitude": LONGITUDE,
                         "timezone": TIMEZONE_NAME,
                         "hourly_variables": ["precipitation", "rain", "weather_code"],
                         "api": "forecast", "collector_version": "1.0.0"})))
    try:
        frame = fetch_live_hourly()
        fetched = utc_now()
        rows=[]
        for r in frame.to_dict(orient="records"):
            rows.append((r["observed_at_local"], LOCATION_KEY, LATITUDE, LONGITUDE,
                         None if pd.isna(r["precipitation"]) else float(r["precipitation"]),
                         None if pd.isna(r["rain"]) else float(r["rain"]),
                         None if pd.isna(r["weather_code"]) else int(r["weather_code"]),
                         r["weather_category"], SOURCE_NAME, TIMEZONE_NAME, run_id, fetched))
        with db.connection() as conn:
            conn.executemany("""INSERT INTO weather_observations
                (observed_at_local, location_key, latitude, longitude, precipitation_mm,
                 rain_mm, weather_code, weather_category, source, source_timezone,
                 weather_run_id, fetched_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(observed_at_local, location_key, source) DO UPDATE SET
                    latitude=excluded.latitude, longitude=excluded.longitude,
                    precipitation_mm=excluded.precipitation_mm, rain_mm=excluded.rain_mm,
                    weather_code=excluded.weather_code, weather_category=excluded.weather_category,
                    weather_run_id=excluded.weather_run_id, fetched_at_utc=excluded.fetched_at_utc""", rows)
            conn.execute("""UPDATE weather_collection_runs SET ended_at_utc=?, status='completed',
                requests_made=1, requests_succeeded=1, observations_received=?, observations_upserted=?
                WHERE weather_run_id=?""", (utc_now(), len(rows), len(rows), run_id))
        db.log_event("INFO", "weather_live_collection", "live_weather_collected",
                     f"Stored {len(rows)} hourly forecast weather records.",
                     {"weather_run_id": run_id, "records": len(rows)})
        return {"weather_run_id": run_id, "records_received": len(rows),
                "records_upserted": len(rows), "status": "completed"}
    except Exception as exc:
        with db.connection() as conn:
            conn.execute("""UPDATE weather_collection_runs SET ended_at_utc=?, status='failed',
                requests_made=1, requests_succeeded=0, error_message=? WHERE weather_run_id=?""",
                (utc_now(), str(exc)[:2000], run_id))
        db.log_event("ERROR", "weather_live_collection", "live_weather_collection_failed",
                     str(exc), {"weather_run_id": run_id})
        raise


def main():
    parser=argparse.ArgumentParser(description="Collect current and near-term hourly T410 weather.")
    parser.add_argument("--db-path")
    args=parser.parse_args()
    result=collect_live_weather(TransitDatabase(db_path=args.db_path))
    print(json.dumps(result, indent=2))

if __name__ == "__main__": main()
