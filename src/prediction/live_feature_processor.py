from __future__ import annotations

import math
import sqlite3
import sys
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DB_PATH  # noqa: E402

ROUTE_ID = "T410"
MATCHER_VERSION = "F_live_causal_v2"
FEATURES = [
    "current_latitude",
    "current_longitude",
    "vehicle_speed",
    "bearing_sin",
    "bearing_cos",
    "current_stop_sequence",
    "scheduled_travel_time_to_next_min",
    "current_stop_delay_min",
    "hour",
    "day_of_week",
    "is_weekend",
    "peak_hour",
    "public_holiday",
    "school_holiday",
    "rainfall",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "weather_category",
]

# These are the same fixed Kuala Lumpur coordinates used to construct the
# historical training weather features.
WEATHER_LATITUDE = 3.1390
WEATHER_LONGITUDE = 101.6869
WEATHER_TIMEZONE = "Asia/Kuala_Lumpur"
WEATHER_LOCATION_KEY = "T410_KL_REFERENCE"
LIVE_WEATHER_SOURCE = "open_meteo_forecast"
ARCHIVE_WEATHER_SOURCE = "open_meteo_archive"



def _parse_local_datetime(value: Any) -> datetime | None:
    if value is None or pd.isna(value):
        return None
    try:
        return pd.Timestamp(value).to_pydatetime().replace(tzinfo=None)
    except Exception:
        return None


def _parse_gtfs_datetime(service_date: str | date, gtfs_time: str) -> datetime:
    """Parse GTFS HH:MM:SS, including service times beyond 24:00."""
    parts = str(gtfs_time).strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid GTFS time: {gtfs_time!r}")
    hours, minutes, seconds = map(int, parts)
    base = datetime.combine(
        pd.Timestamp(service_date).date(), datetime.min.time()
    )
    return base + timedelta(hours=hours, minutes=minutes, seconds=seconds)


def _get_weather_for_hour(
    conn: sqlite3.Connection, target_time: datetime
) -> tuple[float | None, str | None]:
    target_key = target_time.replace(minute=0, second=0, microsecond=0).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    row = conn.execute(
        """
        SELECT precipitation_mm, weather_category
        FROM weather_observations
        WHERE location_key = ? AND observed_at_local = ?
          AND source IN (?, ?)
        ORDER BY CASE source WHEN ? THEN 0 ELSE 1 END,
                 fetched_at_utc DESC
        LIMIT 1
        """,
        (WEATHER_LOCATION_KEY, target_key, LIVE_WEATHER_SOURCE,
         ARCHIVE_WEATHER_SOURCE, LIVE_WEATHER_SOURCE),
    ).fetchone()
    if row is None:
        print(f"WARNING: No stored weather row for {target_key}; model imputation will be used")
        return None, None
    return (float(row[0]) if row[0] is not None else None, row[1])



def _holiday_flags(conn: sqlite3.Connection, service_date: date) -> tuple[int, int]:
    date_text = service_date.isoformat()
    rows = conn.execute(
        """
        SELECT LOWER(calendar_type), is_holiday
        FROM calendar_reference
        WHERE start_date <= ? AND end_date >= ?
        """,
        (date_text, date_text),
    ).fetchall()

    public_holiday = 0
    school_holiday = 0
    for calendar_type, is_holiday in rows:
        if not is_holiday:
            continue
        kind = calendar_type or ""
        if "public" in kind:
            public_holiday = 1
        if "school" in kind:
            school_holiday = 1

    # Match the manually defined school-holiday period used in model training.
    if date(2026, 8, 29) <= service_date <= date(2026, 9, 6):
        school_holiday = 1
    return public_holiday, school_holiday


def _latest_usable_operational_row(conn: sqlite3.Connection) -> sqlite3.Row:
    # Select the newest eligible live-matcher observation that can actually
    # be forecast with an available T410 static GTFS schedule. Older
    # operational rows may reference trip IDs from a different feed version.
    row = conn.execute(
        """
        SELECT o.*
        FROM operational_stop_observations AS o
        WHERE o.match_status = 'matched'
          AND o.experiment_version = ?
          AND o.arrival_time_method = 'gps_observed'
          AND o.actual_arrival_local IS NOT NULL
          AND o.delay_min IS NOT NULL
          AND o.trip_id IS NOT NULL
          AND EXISTS (
              SELECT 1
              FROM static_trips AS t
              INNER JOIN static_routes AS r
                  ON r.feed_version_id = t.feed_version_id
                 AND r.route_id = t.route_id
              INNER JOIN static_stop_times AS current_st
                  ON current_st.feed_version_id = t.feed_version_id
                 AND current_st.trip_id = t.trip_id
                 AND current_st.stop_sequence = o.stop_sequence
              INNER JOIN static_stop_times AS next_st
                  ON next_st.feed_version_id = t.feed_version_id
                 AND next_st.trip_id = t.trip_id
                 AND next_st.stop_sequence > current_st.stop_sequence
              WHERE t.trip_id = o.trip_id
                AND (r.route_short_name = ? OR r.route_long_name = ?)
          )
        ORDER BY COALESCE(o.gps_time_local, o.actual_arrival_local) DESC,
                 o.operational_id DESC
        LIMIT 1
        """,
        (MATCHER_VERSION, ROUTE_ID, ROUTE_ID),
    ).fetchone()
    if row is None:
        counts = conn.execute(
            """
            SELECT experiment_version, match_status, arrival_time_method,
                   COUNT(*) AS records
            FROM operational_stop_observations
            GROUP BY experiment_version, match_status, arrival_time_method
            ORDER BY experiment_version, match_status, arrival_time_method
            """
        ).fetchall()
        details = "\n".join(
            f"  version={r[0]!r}, status={r[1]!r}, method={r[2]!r}: {r[3]}"
            for r in counts
        ) or "  operational_stop_observations is empty"
        raise RuntimeError(
            "No eligible GPS-observed operational row has a matching T410 "
            "static trip schedule with a following stop. Counts:\n" + details
        )
    return row


def _static_schedule_for_trip(
    conn: sqlite3.Connection, trip_id: str, current_sequence: int,
    service_date: date,
) -> tuple[int, datetime, datetime]:
    # GTFS route_id is an internal identifier (e.g. 30000040), not
    # the public route short name (T410). Resolve T410 through static_routes.
    version = conn.execute(
        """
        SELECT MAX(t.feed_version_id)
        FROM static_trips AS t
        INNER JOIN static_routes AS r
            ON r.feed_version_id = t.feed_version_id
           AND r.route_id = t.route_id
        WHERE t.trip_id = ?
          AND (r.route_short_name = ? OR r.route_long_name = ?)
        """,
        (trip_id, ROUTE_ID, ROUTE_ID),
    ).fetchone()[0]
    if version is None:
        raise RuntimeError(f"No T410 static GTFS version found for trip {trip_id!r}.")

    schedule = conn.execute(
        """
        SELECT stop_sequence, arrival_time
        FROM static_stop_times
        WHERE feed_version_id = ? AND trip_id = ?
        ORDER BY stop_sequence
        """,
        (version, trip_id),
    ).fetchall()
    current = next((r for r in schedule if int(r[0]) == int(current_sequence)), None)
    following = next((r for r in schedule if int(r[0]) > int(current_sequence)), None)
    if current is None or following is None:
        raise RuntimeError(
            f"Could not find current stop {current_sequence} and its next stop "
            f"in static schedule for trip {trip_id!r}."
        )

    current_scheduled = _parse_gtfs_datetime(service_date, current[1])
    next_scheduled = _parse_gtfs_datetime(service_date, following[1])
    return int(version), current_scheduled, next_scheduled


def build_live_feature_row(
    db_path: str | Path = DB_PATH,
    fetch_weather: bool = True,
    print_summary: bool = True,
) -> pd.DataFrame:
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        operational = _latest_usable_operational_row(conn)
        service_date_text = str(operational["collection_date"])
        service_date = date.fromisoformat(service_date_text[:10])

        current_sequence = int(operational["stop_sequence"])
        trip_id = str(operational["trip_id"])
        _version_id, scheduled_current, scheduled_next = _static_schedule_for_trip(
            conn, trip_id, current_sequence, service_date
        )
        scheduled_interval = (scheduled_next - scheduled_current).total_seconds() / 60.0
        if scheduled_interval <= 0:
            raise RuntimeError(
                f"Non-positive scheduled interval ({scheduled_interval}) for trip {trip_id}."
            )

        gps_time = _parse_local_datetime(operational["gps_time_local"])
        if gps_time is None:
            gps_time = _parse_local_datetime(operational["collection_time_local"])
        if gps_time is None:
            raise RuntimeError("Latest matched operational row has no usable GPS/collection time.")

        latitude = operational["latitude"]
        longitude = operational["longitude"]
        speed_mps = operational["speed_mps"]
        bearing = operational["vehicle_bearing"]

        bearing_sin = None
        bearing_cos = None
        if bearing is not None:
            radians = math.radians(float(bearing))
            bearing_sin = math.sin(radians)
            bearing_cos = math.cos(radians)

        # Training derives hour/day features from scheduled_arrival.
        hour = scheduled_current.hour
        day_of_week = scheduled_current.weekday()
        is_weekend = int(day_of_week >= 5)
        peak_hour = int(hour in (7, 8, 9, 17, 18, 19))
        public_holiday, school_holiday = _holiday_flags(conn, service_date)

        rainfall, weather_category = (None, None)
        if fetch_weather:
            rainfall, weather_category = _get_weather_for_hour(conn, gps_time)

        feature_values = {
            "current_latitude": float(latitude) if latitude is not None else None,
            "current_longitude": float(longitude) if longitude is not None else None,
            "vehicle_speed": float(speed_mps) if speed_mps is not None else None,
            "bearing_sin": bearing_sin,
            "bearing_cos": bearing_cos,
            "current_stop_sequence": current_sequence,
            "scheduled_travel_time_to_next_min": scheduled_interval,
            "current_stop_delay_min": float(operational["delay_min"]),
            "hour": hour,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "peak_hour": peak_hour,
            "public_holiday": public_holiday,
            "school_holiday": school_holiday,
            "rainfall": rainfall,
            "hour_sin": math.sin(2 * math.pi * hour / 24),
            "hour_cos": math.cos(2 * math.pi * hour / 24),
            "day_of_week_sin": math.sin(2 * math.pi * day_of_week / 7),
            "day_of_week_cos": math.cos(2 * math.pi * day_of_week / 7),
            "weather_category": weather_category,
        }
        feature_df = pd.DataFrame([feature_values], columns=FEATURES)

        if list(feature_df.columns) != FEATURES or len(feature_df) != 1:
            raise AssertionError("Live feature row does not match the required model schema.")

        if print_summary:
            print("T410 live feature row prepared.")
            print(f"Trip ID             : {trip_id}")
            print(f"Vehicle ID          : {operational['vehicle_id']}")
            print(f"Current stop        : {operational['stop_name']} ({current_sequence})")
            print(f"GPS timestamp       : {gps_time}")
            print(f"Scheduled next-stop interval: {scheduled_interval:.2f} minutes")
            print(f"Current stop delay  : {float(operational['delay_min']):.2f} minutes")
            print(f"Weather             : rainfall={rainfall}, category={weather_category}")
            print(f"Feature count       : {len(feature_df.columns)}")
            print("Feature schema      : VALID")
            print("\n", feature_df.to_string(index=False))
        return feature_df
    finally:
        conn.close()


if __name__ == "__main__":
    build_live_feature_row()
