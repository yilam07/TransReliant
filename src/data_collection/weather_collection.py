from __future__ import annotations

import argparse
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests

from database import TransitDatabase, utc_now


OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
REFERENCE_LATITUDE = 3.1390
REFERENCE_LONGITUDE = 101.6869
LOCATION_KEY = "T410_KL_REFERENCE"
TIMEZONE_NAME = "Asia/Kuala_Lumpur"
SOURCE_NAME = "open_meteo_archive"
COLLECTOR_VERSION = "1.0.0"


def classify_weather(code: Any) -> str:
    if pd.isna(code):
        return "Unknown"

    code = int(code)
    if code in [0, 1, 2, 3]:
        return "Clear/Cloudy"
    if code in [51, 53, 55]:
        return "Drizzle"
    if code in [61, 63, 65]:
        return "Rain"
    return "Other"


def infer_date_range(db: TransitDatabase) -> tuple[str, str]:
    rows = db.fetch_all(
        """
        SELECT
            MIN(COALESCE(gps_time_local, collection_time_local)) AS min_time,
            MAX(COALESCE(gps_time_local, collection_time_local)) AS max_time
        FROM operational_stop_observations
        WHERE COALESCE(gps_time_local, collection_time_local) IS NOT NULL
        """
    )
    if not rows or not rows[0]["min_time"] or not rows[0]["max_time"]:
        raise RuntimeError(
            "No usable GPS/collection timestamps were found in "
            "operational_stop_observations. Supply --start-date and --end-date "
            "only if you intend to collect a date range explicitly."
        )

    start = pd.to_datetime(rows[0]["min_time"], errors="coerce")
    end = pd.to_datetime(rows[0]["max_time"], errors="coerce")
    if pd.isna(start) or pd.isna(end):
        raise RuntimeError("Could not parse the operational observation date range.")
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def fetch_hourly_weather(start_date: str, end_date: str) -> pd.DataFrame:
    params = {
        "latitude": REFERENCE_LATITUDE,
        "longitude": REFERENCE_LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "precipitation,rain,weather_code",
        "timezone": TIMEZONE_NAME,
    }

    response = requests.get(
        OPEN_METEO_ARCHIVE_URL,
        params=params,
        timeout=(15, 120),
    )
    response.raise_for_status()
    payload = response.json()

    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise RuntimeError("Open-Meteo response did not contain hourly weather data.")

    frame = pd.DataFrame(hourly)
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    frame = frame.dropna(subset=["time"]).copy()

    # Keep local wall-clock timestamps, consistent with the established
    # Asia/Kuala_Lumpur weather_time merge key.
    frame["observed_at_local"] = frame["time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    frame["weather_category"] = frame["weather_code"].apply(classify_weather)
    frame["precipitation"] = pd.to_numeric(frame.get("precipitation"), errors="coerce")
    frame["rain"] = pd.to_numeric(frame.get("rain"), errors="coerce")
    frame["weather_code"] = pd.to_numeric(frame.get("weather_code"), errors="coerce")

    return frame[
        ["observed_at_local", "precipitation", "rain", "weather_code", "weather_category"]
    ]


def store_weather(
    db: TransitDatabase,
    frame: pd.DataFrame,
    weather_run_id: str,
) -> int:
    fetched_at = utc_now()
    rows = []
    for record in frame.to_dict(orient="records"):
        weather_code = record["weather_code"]
        rows.append(
            {
                "observed_at_local": record["observed_at_local"],
                "location_key": LOCATION_KEY,
                "latitude": REFERENCE_LATITUDE,
                "longitude": REFERENCE_LONGITUDE,
                "precipitation_mm": (
                    None if pd.isna(record["precipitation"]) else float(record["precipitation"])
                ),
                "rain_mm": None if pd.isna(record["rain"]) else float(record["rain"]),
                "weather_code": None if pd.isna(weather_code) else int(weather_code),
                "weather_category": record["weather_category"],
                "source": SOURCE_NAME,
                "source_timezone": TIMEZONE_NAME,
                "weather_run_id": weather_run_id,
                "fetched_at_utc": fetched_at,
            }
        )

    if not rows:
        return 0

    with db.connection() as conn:
        conn.executemany(
            """
            INSERT INTO weather_observations (
                observed_at_local, location_key, latitude, longitude,
                precipitation_mm, rain_mm, weather_code, weather_category,
                source, source_timezone, weather_run_id, fetched_at_utc
            )
            VALUES (
                :observed_at_local, :location_key, :latitude, :longitude,
                :precipitation_mm, :rain_mm, :weather_code, :weather_category,
                :source, :source_timezone, :weather_run_id, :fetched_at_utc
            )
            ON CONFLICT(observed_at_local, location_key, source) DO UPDATE SET
                latitude=excluded.latitude,
                longitude=excluded.longitude,
                precipitation_mm=excluded.precipitation_mm,
                rain_mm=excluded.rain_mm,
                weather_code=excluded.weather_code,
                weather_category=excluded.weather_category,
                source=excluded.source,
                source_timezone=excluded.source_timezone,
                weather_run_id=excluded.weather_run_id,
                fetched_at_utc=excluded.fetched_at_utc
            """,
            rows,
        )
    return len(rows)


def collect_weather(
    db: TransitDatabase,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    if not start_date or not end_date:
        inferred_start, inferred_end = infer_date_range(db)
        start_date = start_date or inferred_start
        end_date = end_date or inferred_end

    start = pd.to_datetime(start_date, errors="raise").date()
    end = pd.to_datetime(end_date, errors="raise").date()
    if end < start:
        raise ValueError("end-date must be on or after start-date")

    start_date = start.isoformat()
    end_date = end.isoformat()
    run_id = f"weather_{uuid.uuid4().hex[:12]}"
    started = utc_now()

    with db.connection() as conn:
        conn.execute(
            """
            INSERT INTO weather_collection_runs (
                weather_run_id, source, started_at_utc, start_date, end_date,
                status, metadata_json
            )
            VALUES (?, ?, ?, ?, ?, 'running', ?)
            """,
            (
                run_id,
                SOURCE_NAME,
                started,
                start_date,
                end_date,
                json.dumps(
                    {
                        "latitude": REFERENCE_LATITUDE,
                        "longitude": REFERENCE_LONGITUDE,
                        "timezone": TIMEZONE_NAME,
                        "hourly_variables": ["precipitation", "rain", "weather_code"],
                        "collector_version": COLLECTOR_VERSION,
                    }
                ),
            ),
        )

    try:
        frame = fetch_hourly_weather(start_date, end_date)
        stored = store_weather(db, frame, run_id)
        with db.connection() as conn:
            conn.execute(
                """
                UPDATE weather_collection_runs
                SET ended_at_utc=?, status='completed', requests_made=1,
                    requests_succeeded=1, observations_received=?,
                    observations_upserted=?
                WHERE weather_run_id=?
                """,
                (utc_now(), len(frame), stored, run_id),
            )

        db.log_event(
            "INFO",
            "weather_collection",
            "historical_weather_collected",
            f"Stored {stored} hourly weather records for {start_date} to {end_date}.",
            {
                "weather_run_id": run_id,
                "start_date": start_date,
                "end_date": end_date,
                "records_received": len(frame),
                "records_upserted": stored,
            },
        )
        return {
            "weather_run_id": run_id,
            "start_date": start_date,
            "end_date": end_date,
            "records_received": len(frame),
            "records_upserted": stored,
            "status": "completed",
        }
    except Exception as exc:
        with db.connection() as conn:
            conn.execute(
                """
                UPDATE weather_collection_runs
                SET ended_at_utc=?, status='failed', requests_made=1,
                    requests_succeeded=0, error_message=?
                WHERE weather_run_id=?
                """,
                (utc_now(), str(exc)[:2000], run_id),
            )
        db.log_event(
            "ERROR",
            "weather_collection",
            "historical_weather_collection_failed",
            str(exc),
            {"weather_run_id": run_id, "start_date": start_date, "end_date": end_date},
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect T410 historical hourly weather.")
    parser.add_argument("--start-date", help="Start date YYYY-MM-DD; defaults to DB coverage.")
    parser.add_argument("--end-date", help="End date YYYY-MM-DD; defaults to DB coverage.")
    parser.add_argument("--db-path", help="Optional SQLite database path.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    db = TransitDatabase(db_path=args.db_path)
    result = collect_weather(db, args.start_date, args.end_date)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
