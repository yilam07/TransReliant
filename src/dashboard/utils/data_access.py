from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "transit_reliant.db"
DB_PATH = Path(os.getenv("TRANSIT_DB_PATH", str(DEFAULT_DB_PATH))).expanduser()
ROUTE_ID = "T410"
ACTIVE_OBSERVATION_MINUTES = int(os.getenv("DASHBOARD_ACTIVE_MINUTES", "5"))
STALE_OBSERVATION_MINUTES = int(os.getenv("DASHBOARD_STALE_MINUTES", "5"))


def db_exists() -> bool:
    return DB_PATH.exists()


@contextmanager
def connect(readonly: bool = True):
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Transit database not found: {DB_PATH}")
    if readonly:
        uri = f"file:{DB_PATH.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=15)
    else:
        conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=15000")
    try:
        yield conn
    finally:
        conn.close()


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def columns(conn: sqlite3.Connection, table: str) -> set[str]:
    if not table_exists(conn, table):
        return set()
    return {r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')}


def read_df(sql: str, params: tuple[Any, ...] = ()) -> pd.DataFrame:
    with connect() as conn:
        return pd.read_sql_query(sql, conn, params=params)


def safe_json(value: Any) -> dict[str, Any]:
    if not value:
        return {}
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def latest_collection_status() -> dict[str, Any]:
    if not db_exists():
        return {"state": "Unavailable", "detail": "Database file not found", "last_update": None}
    try:
        with connect() as conn:
            row = conn.execute("""
                SELECT started_at_utc, ended_at_utc, status, observations_received,
                       observations_stored, error_message
                FROM collection_runs WHERE route_id=?
                ORDER BY COALESCE(ended_at_utc, started_at_utc) DESC LIMIT 1
            """, (ROUTE_ID,)).fetchone()
            obs = conn.execute("""
                SELECT MAX(collected_at_utc) AS collected, MAX(vehicle_timestamp_utc) AS vehicle_time
                FROM vehicle_observations WHERE route_id=?
            """, (ROUTE_ID,)).fetchone()
        last = obs["collected"] if obs else None
        if not last:
            return {"state": "Unavailable", "detail": "No T410 realtime observations stored", "last_update": None}
        ts = pd.to_datetime(last, utc=True, errors="coerce")
        age = (pd.Timestamp.now(tz="UTC") - ts).total_seconds() / 60 if pd.notna(ts) else None
        state = "Operational" if age is not None and age <= STALE_OBSERVATION_MINUTES else "Degraded"
        detail = f"Latest stored observation is {age:.1f} minutes old" if age is not None else "Observation timestamp unavailable"
        if row and row["status"] == "failed":
            state, detail = "Degraded", row["error_message"] or "Latest collection run failed"
        return {"state": state, "detail": detail, "last_update": last,
                "vehicle_timestamp": obs["vehicle_time"] if obs else None,
                "latest_run": dict(row) if row else None, "age_minutes": age}
    except Exception as exc:
        return {"state": "Unavailable", "detail": str(exc), "last_update": None}


def get_trip_options() -> pd.DataFrame:
    return read_df("""
        WITH latest AS (
            SELECT trip_id, vehicle_id, MAX(collected_at_utc) AS last_seen,
                   MAX(observation_id) AS latest_observation_id
            FROM vehicle_observations
            WHERE route_id=? AND trip_id IS NOT NULL
            GROUP BY trip_id, vehicle_id
        )
        SELECT l.trip_id, l.vehicle_id, l.last_seen, l.latest_observation_id,
               v.current_stop_sequence, v.stop_id, v.latitude, v.longitude,
               v.speed_mps, v.bearing_deg, v.current_status,
               o.stop_name AS matched_stop_name, o.stop_sequence AS matched_stop_sequence,
               o.delay_min AS current_delay_min, o.actual_arrival_local, o.arrival_time_method,
               o.experiment_version
        FROM latest l
        JOIN vehicle_observations v ON v.observation_id=l.latest_observation_id
        LEFT JOIN operational_stop_observations o
          ON o.source_observation_id=v.observation_id
        ORDER BY l.last_seen DESC
    """, (ROUTE_ID,))


def get_trip_history() -> pd.DataFrame:
    return read_df("""
        SELECT collection_date, trip_id, vehicle_id,
               MAX(stop_sequence) AS max_stop_sequence,
               COUNT(*) AS matched_or_recorded_stops,
               MAX(gps_time_local) AS last_gps_time,
               SUM(CASE WHEN match_status='matched' AND arrival_time_method='gps_observed' THEN 1 ELSE 0 END) AS gps_matched_stops
        FROM operational_stop_observations
        WHERE trip_id IS NOT NULL
        GROUP BY collection_date, trip_id, vehicle_id
        ORDER BY collection_date DESC, last_gps_time DESC
    """)


def get_selected_vehicle(trip_id: str, vehicle_id: str | None = None) -> pd.DataFrame:
    params: list[Any] = [ROUTE_ID, trip_id]
    sql = """
        SELECT observation_id, collected_at_utc, vehicle_timestamp_utc, trip_id, vehicle_id,
               current_stop_sequence, stop_id, latitude, longitude, speed_mps, bearing_deg,
               current_status, congestion_level, occupancy_status
        FROM vehicle_observations WHERE route_id=? AND trip_id=?
    """
    if vehicle_id:
        sql += " AND vehicle_id=?"
        params.append(vehicle_id)
    sql += " ORDER BY collected_at_utc DESC LIMIT 1"
    return read_df(sql, tuple(params))


def get_static_route_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with connect() as conn:
        version = conn.execute("""
            SELECT MAX(v.version_id) FROM static_feed_versions v
            JOIN static_routes r ON r.feed_version_id=v.version_id
            WHERE r.route_long_name='T410' OR r.route_short_name='T410'
        """).fetchone()[0]
        if version is None:
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        shapes = pd.read_sql_query("""
            SELECT sh.shape_id, sh.shape_pt_sequence, sh.shape_pt_lat, sh.shape_pt_lon
            FROM static_shapes sh JOIN static_trips tr
              ON tr.feed_version_id=sh.feed_version_id AND tr.shape_id=sh.shape_id
            WHERE sh.feed_version_id=? AND tr.route_id=(
                SELECT route_id FROM static_routes WHERE feed_version_id=? AND
                (route_long_name='T410' OR route_short_name='T410') LIMIT 1)
            GROUP BY sh.shape_id, sh.shape_pt_sequence
            ORDER BY sh.shape_id, sh.shape_pt_sequence
        """, conn, params=(version, version))
        stops = pd.read_sql_query("""
            SELECT DISTINCT s.stop_id, s.stop_name, s.latitude, s.longitude
            FROM static_stops s JOIN static_stop_times st
              ON st.feed_version_id=s.feed_version_id AND st.stop_id=s.stop_id
            JOIN static_trips tr ON tr.feed_version_id=st.feed_version_id AND tr.trip_id=st.trip_id
            WHERE s.feed_version_id=? AND tr.route_id=(
                SELECT route_id FROM static_routes WHERE feed_version_id=? AND
                (route_long_name='T410' OR route_short_name='T410') LIMIT 1)
        """, conn, params=(version, version))
        schedule = pd.read_sql_query("""
            SELECT tr.trip_id, tr.direction_id, tr.trip_headsign, tr.shape_id,
                   st.stop_sequence, st.stop_id, st.arrival_time, st.departure_time,
                   s.stop_name, s.latitude, s.longitude
            FROM static_trips tr JOIN static_stop_times st
              ON st.feed_version_id=tr.feed_version_id AND st.trip_id=tr.trip_id
            JOIN static_stops s ON s.feed_version_id=st.feed_version_id AND s.stop_id=st.stop_id
            WHERE tr.feed_version_id=? AND tr.route_id=(
                SELECT route_id FROM static_routes WHERE feed_version_id=? AND
                (route_long_name='T410' OR route_short_name='T410') LIMIT 1)
            ORDER BY tr.trip_id, CAST(st.stop_sequence AS INTEGER)
        """, conn, params=(version, version))
    return shapes, stops, schedule


def get_forecast(trip_id: str, collection_date: str | None = None, vehicle_id: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    params: list[Any] = [ROUTE_ID, trip_id]
    sql = """
        SELECT forecast_id, created_at_utc, origin_time_local, collection_date, trip_id,
               vehicle_id, model_version, forecast_type, status, origin_stop_id,
               origin_stop_sequence, metadata_json
        FROM forecasts WHERE route_id=? AND trip_id=? AND status='completed'
    """
    if collection_date:
        sql += " AND collection_date=?"
        params.append(collection_date)
    if vehicle_id:
        sql += " AND vehicle_id=?"
        params.append(vehicle_id)
    sql += " ORDER BY created_at_utc DESC LIMIT 1"
    with connect() as conn:
        head = pd.read_sql_query(sql, conn, params=tuple(params))
        if head.empty:
            return head, pd.DataFrame()
        steps = pd.read_sql_query("""
            SELECT forecast_horizon, stop_id, stop_name, stop_sequence,
                   scheduled_arrival_local, predicted_arrival_local, actual_arrival_local,
                   predicted_delay_min, actual_delay_min, recursive_assumptions_json
            FROM forecast_steps WHERE forecast_id=? ORDER BY forecast_horizon
        """, conn, params=(head.iloc[0]["forecast_id"],))
    return head, steps


def get_transfer_risks(trip_id: str, collection_date: str | None = None, vehicle_id: str | None = None) -> pd.DataFrame:
    params: list[Any] = [trip_id]
    sql = """
        SELECT * FROM transfer_risk_estimates WHERE trip_id=?
    """
    if collection_date:
        sql += " AND collection_date=?"
        params.append(collection_date)
    if vehicle_id:
        sql += " AND vehicle_id=?"
        params.append(vehicle_id)
    sql += " ORDER BY calculated_at_utc DESC"
    return read_df(sql, tuple(params))


def get_recent_events(limit: int = 100) -> pd.DataFrame:
    return read_df("""
        SELECT event_id, occurred_at_utc, severity, component, event_type, message, details_json
        FROM system_events ORDER BY occurred_at_utc DESC LIMIT ?
    """, (limit,))


def get_calibration() -> pd.DataFrame:
    return read_df("""
        SELECT calibration_version, model_version, calibration_start_date, calibration_end_date,
               collection_date, forecast_id, trip_id, vehicle_id, stop_id, stop_name,
               forecast_horizon, arrival_residual_min, journey_cluster, imported_at_utc
        FROM forecast_residual_calibration ORDER BY collection_date, forecast_horizon
    """)


def get_calibration_for_profiles(profiles: list[tuple[str, int]]) -> pd.DataFrame:
    """Fetch only stop/horizon residual pools required by the live transfer cards."""
    unique_profiles = sorted({(str(stop_id), int(horizon)) for stop_id, horizon in profiles})
    if not unique_profiles:
        return pd.DataFrame(columns=[
            "calibration_version", "model_version", "calibration_start_date",
            "calibration_end_date", "collection_date", "forecast_id", "trip_id",
            "vehicle_id", "stop_id", "stop_name", "forecast_horizon",
            "arrival_residual_min", "journey_cluster", "imported_at_utc"
        ])
    clauses = " OR ".join("(stop_id=? AND forecast_horizon=?)" for _ in unique_profiles)
    params: list[Any] = []
    for stop_id, horizon in unique_profiles:
        params.extend([stop_id, horizon])
    return read_df(f"""
        SELECT calibration_version, model_version, calibration_start_date, calibration_end_date,
               collection_date, forecast_id, trip_id, vehicle_id, stop_id, stop_name,
               forecast_horizon, arrival_residual_min, journey_cluster, imported_at_utc
        FROM forecast_residual_calibration
        WHERE {clauses}
        ORDER BY stop_id, forecast_horizon, collection_date
    """, tuple(params))



def reconcile_forecast_actuals() -> int:
    """Attach later GPS-observed stop arrivals to previously saved live forecasts.

    This is operational rolling-origin monitoring, not held-out model evaluation.
    Only same-date/trip/vehicle/stop matches from the causal live matcher with
    arrival_time_method='gps_observed' are eligible. Shared-GPS schedule-offset
    estimates are deliberately excluded. A stop outcome is attached only when
    its local arrival timestamp is later than the forecast's UTC creation time.
    Existing actual fields are never overwritten.

    Returns the number of forecast-step rows updated.
    """
    from zoneinfo import ZoneInfo

    local_tz = ZoneInfo("Asia/Kuala_Lumpur")
    updated = 0
    with connect(readonly=False) as conn:
        required = {
            "forecasts": {"forecast_id", "created_at_utc", "collection_date", "trip_id", "vehicle_id", "route_id", "forecast_type", "status"},
            "forecast_steps": {"forecast_step_id", "forecast_id", "stop_id", "stop_sequence", "actual_arrival_local", "actual_delay_min"},
            "operational_stop_observations": {"collection_date", "trip_id", "vehicle_id", "stop_id", "stop_sequence", "actual_arrival_local", "delay_min", "match_status", "experiment_version", "arrival_time_method"},
        }
        for table, expected in required.items():
            if not expected.issubset(columns(conn, table)):
                return 0

        rows = conn.execute("""
            SELECT s.forecast_step_id, f.created_at_utc, o.actual_arrival_local, o.delay_min
            FROM forecasts AS f
            JOIN forecast_steps AS s ON s.forecast_id = f.forecast_id
            JOIN operational_stop_observations AS o
              ON o.collection_date = f.collection_date
             AND o.trip_id = f.trip_id
             AND COALESCE(o.vehicle_id, '') = COALESCE(f.vehicle_id, '')
             AND o.stop_id = s.stop_id
             AND o.stop_sequence = s.stop_sequence
            WHERE f.route_id = ?
              AND f.forecast_type = 'recursive_live'
              AND f.status = 'completed'
              AND s.actual_arrival_local IS NULL
              AND o.match_status = 'matched'
              AND o.experiment_version = 'F_live_causal_v2'
              AND o.arrival_time_method = 'gps_observed'
              AND o.actual_arrival_local IS NOT NULL
              AND o.delay_min IS NOT NULL
            ORDER BY s.forecast_step_id, o.actual_arrival_local
        """, (ROUTE_ID,)).fetchall()

        seen_steps: set[int] = set()
        for row in rows:
            step_id = int(row["forecast_step_id"])
            if step_id in seen_steps:
                continue
            try:
                created = pd.to_datetime(row["created_at_utc"], utc=True, errors="coerce")
                actual = pd.Timestamp(row["actual_arrival_local"])
                if actual.tzinfo is None:
                    actual = actual.tz_localize(local_tz)
                else:
                    actual = actual.tz_convert(local_tz)
                if pd.isna(created) or actual.tz_convert("UTC") <= created:
                    continue
                actual_local = actual.strftime("%Y-%m-%dT%H:%M:%S")
                cursor = conn.execute("""
                    UPDATE forecast_steps
                    SET actual_arrival_local = ?, actual_delay_min = ?
                    WHERE forecast_step_id = ? AND actual_arrival_local IS NULL
                """, (actual_local, float(row["delay_min"]), step_id))
                if cursor.rowcount == 1:
                    updated += 1
                    seen_steps.add(step_id)
            except (TypeError, ValueError, OverflowError):
                continue
        conn.commit()
    return updated

def get_forecast_evaluation() -> pd.DataFrame:
    """Read already-persisted live forecast evaluation outcomes.

    Reconciliation is intentionally not triggered by dashboard reads because
    scanning and updating historical forecast rows on every Streamlit rerun is
    expensive. The reconciliation helper remains available for explicit use.
    """
    return read_df("""
        SELECT f.collection_date, f.trip_id, f.vehicle_id, f.forecast_type, f.model_version,
               s.forecast_horizon, s.stop_id, s.stop_name, s.predicted_arrival_local,
               s.actual_arrival_local, s.predicted_delay_min, s.actual_delay_min,
               s.recursive_assumptions_json
        FROM forecasts f JOIN forecast_steps s ON s.forecast_id=f.forecast_id
        WHERE f.route_id=? AND f.status='completed'
          AND s.predicted_arrival_local IS NOT NULL AND s.actual_arrival_local IS NOT NULL
    """, (ROUTE_ID,))


def get_reliability_source() -> pd.DataFrame:
    # Read causal GPS arrivals and enrich them with weather/calendar context.
    base = read_df('''
        SELECT o.operational_id, o.source_observation_id, o.collection_date,
               o.trip_id, o.vehicle_id, o.stop_sequence, o.stop_id, o.stop_name,
               o.scheduled_arrival_local, o.actual_arrival_local, o.estimated_arrival_local,
               o.gps_time_local, o.collection_time_local, o.delay_min,
               o.arrival_time_method, o.experiment_version, o.match_status,
               t.direction_id, t.shape_id
        FROM operational_stop_observations o
        LEFT JOIN (
            SELECT trip_id, direction_id, shape_id FROM static_trips
            WHERE feed_version_id=(SELECT MAX(version_id) FROM static_feed_versions)
        ) t ON t.trip_id=o.trip_id
        WHERE o.match_status='matched'
          AND o.experiment_version='F_live_causal_v2'
          AND o.arrival_time_method='gps_observed'
          AND o.actual_arrival_local IS NOT NULL
          AND o.scheduled_arrival_local IS NOT NULL
          AND o.delay_min IS NOT NULL
        ORDER BY o.collection_date, o.trip_id, o.vehicle_id, o.stop_sequence
    ''')
    if base.empty:
        return base

    base["weather_match_time"] = pd.to_datetime(
        base["gps_time_local"].fillna(base["collection_time_local"]), errors="coerce"
    ).dt.floor("h")
    base["service_date_key"] = pd.to_datetime(base["collection_date"], errors="coerce").dt.strftime("%Y-%m-%d")

    try:
        weather = read_df('''
            SELECT observed_at_local, location_key, precipitation_mm, rain_mm,
                   weather_category, weather_code, source, fetched_at_utc
            FROM weather_observations
            WHERE location_key='T410_KL_REFERENCE'
        ''')
    except Exception:
        weather = pd.DataFrame()
    if not weather.empty:
        weather["weather_match_time"] = pd.to_datetime(weather["observed_at_local"], errors="coerce").dt.floor("h")
        weather["_source_rank"] = weather["source"].map(
            lambda value: 0 if str(value).lower() == "open_meteo_archive" else 1
        )
        weather = (weather.dropna(subset=["weather_match_time"])
                   .sort_values(["weather_match_time", "_source_rank", "fetched_at_utc"])
                   .drop_duplicates("weather_match_time", keep="first"))
        base = base.merge(
            weather[["weather_match_time", "precipitation_mm", "rain_mm",
                     "weather_category", "weather_code", "source"]],
            on="weather_match_time", how="left"
        ).rename(columns={"precipitation_mm": "rainfall", "source": "weather_source"})
    else:
        base["rainfall"] = np.nan
        base["rain_mm"] = np.nan
        base["weather_category"] = pd.NA
        base["weather_code"] = np.nan
        base["weather_source"] = pd.NA

    try:
        calendar = read_df('''
            SELECT calendar_type, start_date, end_date, is_holiday
            FROM calendar_reference WHERE is_holiday=1
        ''')
    except Exception:
        calendar = pd.DataFrame()
    base["public_holiday"] = pd.Series(pd.NA, index=base.index, dtype="Int64")
    base["school_holiday"] = pd.Series(pd.NA, index=base.index, dtype="Int64")
    if not calendar.empty:
        calendar["calendar_type_norm"] = (
            calendar["calendar_type"].astype(str).str.strip().str.lower()
            .str.replace(r"[^a-z0-9]+", "_", regex=True)
        )
        calendar["start_date_key"] = pd.to_datetime(
            calendar["start_date"], errors="coerce"
        ).dt.strftime("%Y-%m-%d")
        calendar["end_date_key"] = pd.to_datetime(
            calendar["end_date"], errors="coerce"
        ).dt.strftime("%Y-%m-%d")
        calendar["is_holiday"] = pd.to_numeric(calendar["is_holiday"], errors="coerce")
        type_rules = (
            ("public_holiday", r"public|national|gazette"),
            ("school_holiday", r"school|academic"),
        )
        for flag, pattern in type_rules:
            subset = calendar[
                calendar["calendar_type_norm"].str.contains(pattern, na=False, regex=True)
                & calendar["is_holiday"].eq(1)
                & calendar["start_date_key"].notna()
                & calendar["end_date_key"].notna()
            ]
            if not subset.empty:
                base[flag] = 0
                for _, event in subset.iterrows():
                    mask = base["service_date_key"].between(
                        event["start_date_key"], event["end_date_key"]
                    )
                    base.loc[mask, flag] = 1
    return base


def get_reliability_sample_quality() -> pd.DataFrame:
    return read_df("""
        SELECT experiment_version, arrival_time_method, match_status, COUNT(*) AS records
        FROM operational_stop_observations GROUP BY 1,2,3 ORDER BY records DESC
    """)


def get_model_metadata() -> pd.DataFrame:
    return read_df("SELECT * FROM model_versions ORDER BY created_at_utc DESC")


def get_pipeline_timestamps() -> dict[str, Any]:
    """Read the three dashboard pipeline timestamps using one SQLite connection."""
    with connect() as conn:
        matched = conn.execute(
            "SELECT MAX(gps_time_local) FROM operational_stop_observations"
        ).fetchone()[0]
        forecast = conn.execute(
            "SELECT MAX(created_at_utc) FROM forecasts WHERE route_id=? AND status='completed'",
            (ROUTE_ID,),
        ).fetchone()[0]
        risk = conn.execute(
            "SELECT MAX(calculated_at_utc) FROM transfer_risk_estimates"
        ).fetchone()[0]
    return {"matched": matched, "forecast": forecast, "risk": risk}


def get_operational_alerts() -> pd.DataFrame:
    """Latest persisted forecast steps outside the established ±5-minute OTP band."""
    return read_df("""
        WITH latest AS (
            SELECT trip_id, MAX(created_at_utc) AS created_at_utc
            FROM forecasts WHERE route_id=? AND status='completed'
            GROUP BY trip_id
        )
        SELECT f.trip_id, f.created_at_utc, s.forecast_horizon, s.stop_name,
               s.predicted_delay_min
        FROM latest l JOIN forecasts f
          ON f.trip_id=l.trip_id AND f.created_at_utc=l.created_at_utc
        JOIN forecast_steps s ON s.forecast_id=f.forecast_id
        WHERE ABS(s.predicted_delay_min) > 5
        ORDER BY f.created_at_utc DESC, s.forecast_horizon
    """, (ROUTE_ID,))
