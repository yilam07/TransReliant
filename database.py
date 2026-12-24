from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence


SCHEMA_VERSION = 4
DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "transit_reliant.db"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


SCHEMA_SQL = r"""
CREATE TABLE IF NOT EXISTS schema_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS collection_runs (
    run_id TEXT PRIMARY KEY,
    source TEXT NOT NULL DEFAULT 'GTFS-Realtime',
    route_id TEXT NOT NULL DEFAULT 'T410',
    started_at_utc TEXT NOT NULL,
    ended_at_utc TEXT,
    status TEXT NOT NULL DEFAULT 'running'
        CHECK(status IN ('running','completed','partial','failed')),
    requests_made INTEGER NOT NULL DEFAULT 0,
    requests_succeeded INTEGER NOT NULL DEFAULT 0,
    observations_received INTEGER NOT NULL DEFAULT 0,
    observations_stored INTEGER NOT NULL DEFAULT 0,
    feed_timestamp_utc TEXT,
    collector_version TEXT,
    error_message TEXT,
    metadata_json TEXT
);

CREATE TABLE IF NOT EXISTS vehicle_observations (
    observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    collected_at_utc TEXT NOT NULL,
    feed_timestamp_utc TEXT,
    vehicle_timestamp_utc TEXT,
    entity_id TEXT,
    route_id TEXT NOT NULL,
    trip_id TEXT,
    vehicle_id TEXT,
    vehicle_label TEXT,
    license_plate TEXT,
    current_status TEXT,
    current_stop_sequence INTEGER,
    stop_id TEXT,
    latitude REAL,
    longitude REAL,
    position_accuracy_m REAL,
    speed_mps REAL,
    bearing_deg REAL,
    odometer_m REAL,
    congestion_level TEXT,
    occupancy_status TEXT,
    raw_json TEXT NOT NULL,
    archive_file TEXT,
    FOREIGN KEY(run_id) REFERENCES collection_runs(run_id)
);
CREATE INDEX IF NOT EXISTS idx_vehicle_obs_time ON vehicle_observations(collected_at_utc);
CREATE INDEX IF NOT EXISTS idx_vehicle_obs_route_time ON vehicle_observations(route_id, collected_at_utc);
CREATE INDEX IF NOT EXISTS idx_vehicle_obs_trip ON vehicle_observations(trip_id, vehicle_id);
CREATE INDEX IF NOT EXISTS idx_vehicle_obs_stop ON vehicle_observations(stop_id, collected_at_utc);

CREATE TABLE IF NOT EXISTS static_feed_versions (
    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
    feed_name TEXT NOT NULL,
    route_id TEXT,
    downloaded_at_utc TEXT NOT NULL,
    effective_start_date TEXT,
    effective_end_date TEXT,
    source_url TEXT,
    checksum TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS static_routes (
    feed_version_id INTEGER NOT NULL,
    route_id TEXT NOT NULL,
    agency_id TEXT,
    route_short_name TEXT,
    route_long_name TEXT,
    route_type INTEGER,
    PRIMARY KEY(feed_version_id, route_id),
    FOREIGN KEY(feed_version_id) REFERENCES static_feed_versions(version_id)
);

CREATE TABLE IF NOT EXISTS static_stops (
    feed_version_id INTEGER NOT NULL,
    stop_id TEXT NOT NULL,
    stop_code TEXT,
    stop_name TEXT,
    latitude REAL,
    longitude REAL,
    PRIMARY KEY(feed_version_id, stop_id),
    FOREIGN KEY(feed_version_id) REFERENCES static_feed_versions(version_id)
);

CREATE TABLE IF NOT EXISTS static_trips (
    feed_version_id INTEGER NOT NULL,
    trip_id TEXT NOT NULL,
    route_id TEXT,
    service_id TEXT,
    shape_id TEXT,
    direction_id INTEGER,
    trip_headsign TEXT,
    PRIMARY KEY(feed_version_id, trip_id),
    FOREIGN KEY(feed_version_id) REFERENCES static_feed_versions(version_id)
);

CREATE TABLE IF NOT EXISTS static_stop_times (
    feed_version_id INTEGER NOT NULL,
    trip_id TEXT NOT NULL,
    stop_sequence INTEGER NOT NULL,
    stop_id TEXT NOT NULL,
    arrival_time TEXT,
    departure_time TEXT,
    PRIMARY KEY(feed_version_id, trip_id, stop_sequence),
    FOREIGN KEY(feed_version_id) REFERENCES static_feed_versions(version_id)
);

CREATE TABLE IF NOT EXISTS static_shapes (
    feed_version_id INTEGER NOT NULL,
    shape_id TEXT NOT NULL,
    shape_pt_sequence INTEGER NOT NULL,
    shape_pt_lat REAL NOT NULL,
    shape_pt_lon REAL NOT NULL,
    shape_dist_traveled REAL,
    PRIMARY KEY(feed_version_id, shape_id, shape_pt_sequence),
    FOREIGN KEY(feed_version_id) REFERENCES static_feed_versions(version_id)
);

CREATE TABLE IF NOT EXISTS calendar_reference (
    calendar_id INTEGER PRIMARY KEY AUTOINCREMENT,
    calendar_type TEXT NOT NULL,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    is_holiday INTEGER NOT NULL CHECK(is_holiday IN (0,1)),
    description TEXT,
    source TEXT,
    source_version TEXT,
    UNIQUE(calendar_type, start_date, end_date, description)
);

CREATE TABLE IF NOT EXISTS operational_stop_observations (
    operational_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_observation_id INTEGER,
    collection_date TEXT NOT NULL,
    trip_id TEXT NOT NULL,
    vehicle_id TEXT,
    stop_sequence INTEGER NOT NULL,
    stop_id TEXT,
    stop_name TEXT,
    shape_id TEXT,
    scheduled_arrival_local TEXT,
    collection_time_local TEXT,
    gps_time_local TEXT,
    actual_arrival_local TEXT,
    delay_min REAL,
    latitude REAL,
    longitude REAL,
    speed_mps REAL,
    vehicle_bearing REAL,
    distance_m REAL,
    cross_track_distance_m REAL,
    route_bearing REAL,
    bearing_difference_deg REAL,
    gps_route_measure REAL,
    stop_route_measure REAL,
    along_route_difference REAL,
    stop_measure_source TEXT,
    candidate_count INTEGER,
    candidate_score REAL,
    geometry_review_flag TEXT,
    match_status TEXT NOT NULL,
    gps_row_id TEXT,
    experiment_version TEXT NOT NULL DEFAULT 'F_chronological_route_sequence',
    diagnostics_json TEXT,
    FOREIGN KEY(source_observation_id) REFERENCES vehicle_observations(observation_id)
);
CREATE INDEX IF NOT EXISTS idx_operational_trip
    ON operational_stop_observations(collection_date, trip_id, vehicle_id, stop_sequence);
CREATE INDEX IF NOT EXISTS idx_operational_match
    ON operational_stop_observations(match_status, collection_date);


CREATE TABLE IF NOT EXISTS model_versions (
    model_version TEXT PRIMARY KEY,
    model_type TEXT NOT NULL,
    target_name TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    feature_set_version TEXT NOT NULL,
    training_start_date TEXT,
    training_end_date TEXT,
    validation_metrics_json TEXT,
    test_metrics_json TEXT,
    is_active INTEGER NOT NULL DEFAULT 0 CHECK(is_active IN (0,1)),
    created_at_utc TEXT NOT NULL,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS forecasts (
    forecast_id TEXT PRIMARY KEY,
    created_at_utc TEXT NOT NULL,
    origin_time_local TEXT,
    collection_date TEXT NOT NULL,
    trip_id TEXT,
    vehicle_id TEXT,
    route_id TEXT NOT NULL DEFAULT 'T410',
    origin_stop_id TEXT,
    origin_stop_sequence INTEGER,
    origin_observation_id INTEGER,
    origin_feature_id INTEGER,
    model_version TEXT NOT NULL,
    forecast_type TEXT NOT NULL DEFAULT 'recursive',
    status TEXT NOT NULL DEFAULT 'completed',
    metadata_json TEXT,
    FOREIGN KEY(origin_observation_id) REFERENCES vehicle_observations(observation_id),
    FOREIGN KEY(model_version) REFERENCES model_versions(model_version)
);
CREATE INDEX IF NOT EXISTS idx_forecasts_date_trip
    ON forecasts(collection_date, trip_id, created_at_utc);

CREATE TABLE IF NOT EXISTS forecast_steps (
    forecast_step_id INTEGER PRIMARY KEY AUTOINCREMENT,
    forecast_id TEXT NOT NULL,
    forecast_horizon INTEGER NOT NULL,
    stop_id TEXT,
    stop_name TEXT,
    stop_sequence INTEGER,
    scheduled_arrival_local TEXT,
    predicted_arrival_local TEXT,
    actual_arrival_local TEXT,
    predicted_delay_min REAL,
    actual_delay_min REAL,
    recursive_assumptions_json TEXT,
    FOREIGN KEY(forecast_id) REFERENCES forecasts(forecast_id) ON DELETE CASCADE,
    UNIQUE(forecast_id, forecast_horizon)
);
CREATE INDEX IF NOT EXISTS idx_forecast_steps_stop
    ON forecast_steps(stop_id, forecast_horizon);

CREATE TABLE IF NOT EXISTS walking_time_config (
    config_id INTEGER PRIMARY KEY AUTOINCREMENT,
    transfer_stop_id TEXT NOT NULL,
    transfer_stop_name TEXT NOT NULL,
    walking_time_min REAL NOT NULL CHECK(walking_time_min >= 0),
    method TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK(is_active IN (0,1)),
    effective_from TEXT NOT NULL,
    effective_to TEXT,
    updated_at_utc TEXT NOT NULL,
    notes TEXT
);
CREATE INDEX IF NOT EXISTS idx_walking_active
    ON walking_time_config(transfer_stop_id, is_active);

CREATE TABLE IF NOT EXISTS rail_departure_opportunities (
    rail_departure_id INTEGER PRIMARY KEY AUTOINCREMENT,
    service_date TEXT NOT NULL,
    station_stop_id TEXT NOT NULL,
    route_id TEXT NOT NULL,
    direction_id INTEGER NOT NULL,
    trip_id_template TEXT,
    service_id TEXT,
    trip_headsign TEXT,
    nominal_arrival_local TEXT NOT NULL,
    nominal_departure_local TEXT NOT NULL,
    timezone_name TEXT NOT NULL DEFAULT 'Asia/Kuala_Lumpur',
    headway_minutes REAL NOT NULL,
    station_dwell_seconds REAL,
    timetable_version_id INTEGER,
    source_note TEXT,
    FOREIGN KEY(timetable_version_id) REFERENCES static_feed_versions(version_id),
    UNIQUE(service_date, station_stop_id, direction_id, nominal_departure_local)
);
CREATE INDEX IF NOT EXISTS idx_rail_opportunities
    ON rail_departure_opportunities(service_date, station_stop_id, direction_id, nominal_departure_local);

CREATE TABLE IF NOT EXISTS forecast_residual_calibration (
    calibration_id INTEGER PRIMARY KEY AUTOINCREMENT,
    calibration_version TEXT NOT NULL,
    model_version TEXT NOT NULL,
    calibration_start_date TEXT NOT NULL,
    calibration_end_date TEXT NOT NULL,
    collection_date TEXT NOT NULL,
    forecast_id TEXT NOT NULL,
    trip_id TEXT,
    vehicle_id TEXT,
    stop_id TEXT NOT NULL,
    stop_name TEXT,
    forecast_horizon INTEGER NOT NULL,
    arrival_residual_min REAL NOT NULL,
    journey_cluster TEXT NOT NULL,
    source_file TEXT,
    imported_at_utc TEXT NOT NULL,
    UNIQUE(calibration_version, forecast_id, stop_id, forecast_horizon)
);
CREATE INDEX IF NOT EXISTS idx_calibration_lookup
    ON forecast_residual_calibration(calibration_version, stop_id, forecast_horizon);
CREATE INDEX IF NOT EXISTS idx_calibration_journey
    ON forecast_residual_calibration(journey_cluster);

CREATE TABLE IF NOT EXISTS transfer_risk_estimates (
    risk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    calculated_at_utc TEXT NOT NULL,
    collection_date TEXT NOT NULL,
    trip_id TEXT,
    vehicle_id TEXT,
    transfer_stop_id TEXT NOT NULL,
    transfer_stop_name TEXT,
    predicted_bus_arrival_local TEXT,
    predicted_platform_arrival_local TEXT,
    nominal_train_departure_local TEXT,
    walking_time_min REAL NOT NULL,
    transfer_buffer_min REAL,
    estimated_miss_probability REAL,
    sample_count INTEGER,
    calibration_version TEXT,
    model_version TEXT,
    risk_method TEXT NOT NULL,
    assumptions_json TEXT,
    FOREIGN KEY(model_version) REFERENCES model_versions(model_version)
);
CREATE INDEX IF NOT EXISTS idx_transfer_risk_time
    ON transfer_risk_estimates(collection_date, transfer_stop_id, calculated_at_utc);






CREATE TABLE IF NOT EXISTS weather_collection_runs (
    weather_run_id TEXT PRIMARY KEY,
    source TEXT NOT NULL DEFAULT 'Open-Meteo Archive',
    started_at_utc TEXT NOT NULL,
    ended_at_utc TEXT,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running'
        CHECK(status IN ('running','completed','partial','failed')),
    requests_made INTEGER NOT NULL DEFAULT 0,
    requests_succeeded INTEGER NOT NULL DEFAULT 0,
    observations_received INTEGER NOT NULL DEFAULT 0,
    observations_upserted INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    metadata_json TEXT
);

CREATE TABLE IF NOT EXISTS weather_observations (
    weather_id INTEGER PRIMARY KEY AUTOINCREMENT,
    observed_at_local TEXT NOT NULL,
    location_key TEXT NOT NULL DEFAULT 'T410_KL_REFERENCE',
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    precipitation_mm REAL,
    rain_mm REAL,
    weather_code INTEGER,
    weather_category TEXT NOT NULL DEFAULT 'Unknown',
    source TEXT NOT NULL DEFAULT 'Open-Meteo Archive',
    source_timezone TEXT NOT NULL DEFAULT 'Asia/Kuala_Lumpur',
    weather_run_id TEXT,
    fetched_at_utc TEXT NOT NULL,
    UNIQUE(observed_at_local, location_key),
    FOREIGN KEY(weather_run_id) REFERENCES weather_collection_runs(weather_run_id)
);
CREATE INDEX IF NOT EXISTS idx_weather_observed_time
    ON weather_observations(observed_at_local);
CREATE INDEX IF NOT EXISTS idx_weather_location_time
    ON weather_observations(location_key, observed_at_local);

CREATE TABLE IF NOT EXISTS system_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    occurred_at_utc TEXT NOT NULL,
    severity TEXT NOT NULL CHECK(severity IN ('INFO','WARNING','ERROR','CRITICAL')),
    component TEXT NOT NULL,
    event_type TEXT NOT NULL,
    message TEXT NOT NULL,
    details_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_system_events_time
    ON system_events(occurred_at_utc, severity);
"""


class TransitDatabase:
    def __init__(self, db_path: str | Path | None = None, timeout: float = 30.0):
        configured = db_path or os.getenv("TRANSIT_DB_PATH")
        self.db_path = Path(configured).expanduser() if configured else DEFAULT_DB_PATH
        self.timeout = timeout
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialise()

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(self.db_path, timeout=self.timeout)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA busy_timeout = 30000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialise(self) -> None:
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL)
            # Idempotent schema migration: preserve all existing observations and add weather storage.
            columns = {row["name"] for row in conn.execute(
                "PRAGMA table_info(vehicle_observations)"
            )}
            if "vehicle_timestamp_utc" not in columns:
                conn.execute(
                    "ALTER TABLE vehicle_observations ADD COLUMN vehicle_timestamp_utc TEXT"
                )
            conn.execute(
                """INSERT INTO schema_metadata(key, value, updated_at_utc)
                   VALUES('schema_version', ?, ?)
                   ON CONFLICT(key) DO UPDATE SET
                     value=excluded.value, updated_at_utc=excluded.updated_at_utc""",
                (str(SCHEMA_VERSION), utc_now()),
            )

    @staticmethod
    def _json(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, default=str)

    def insert(self, table: str, values: Mapping[str, Any]) -> int:
        if not values:
            raise ValueError("values cannot be empty")
        columns = list(values)
        placeholders = ", ".join("?" for _ in columns)
        sql = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})"
        with self.connection() as conn:
            cursor = conn.execute(sql, [values[c] for c in columns])
            return int(cursor.lastrowid)

    def insert_many(self, table: str, rows: Iterable[Mapping[str, Any]]) -> int:
        rows = list(rows)
        if not rows:
            return 0
        columns = list(rows[0])
        if any(list(row) != columns for row in rows):
            raise ValueError("All rows must have identical keys in identical order")
        placeholders = ", ".join("?" for _ in columns)
        sql = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})"
        with self.connection() as conn:
            conn.executemany(sql, ([row[c] for c in columns] for row in rows))
        return len(rows)

    def fetch_all(
        self, sql: str, params: Sequence[Any] = ()
    ) -> list[dict[str, Any]]:
        if not sql.lstrip().lower().startswith(("select", "with", "pragma")):
            raise ValueError("fetch_all only accepts SELECT, WITH or PRAGMA queries")
        with self.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

    def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        with self.connection() as conn:
            cursor = conn.execute(sql, params)
            return cursor.rowcount

    def log_event(
        self,
        severity: str,
        component: str,
        event_type: str,
        message: str,
        details: Optional[Mapping[str, Any]] = None,
    ) -> int:
        severity = severity.upper()
        if severity not in {"INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("Invalid severity")
        return self.insert(
            "system_events",
            {
                "occurred_at_utc": utc_now(),
                "severity": severity,
                "component": component,
                "event_type": event_type,
                "message": message,
                "details_json": self._json(details) if details is not None else None,
            },
        )

    def create_collection_run(
        self, run_id: str, started_at_utc: str | None = None,
        collector_version: str | None = None, metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.insert(
            "collection_runs",
            {
                "run_id": run_id,
                "route_id": "T410",
                "started_at_utc": started_at_utc or utc_now(),
                "collector_version": collector_version,
                "metadata_json": self._json(metadata) if metadata is not None else None,
            },
        )

    def finish_collection_run(
        self, run_id: str, status: str, *, requests_made: int = 0,
        requests_succeeded: int = 0, observations_received: int = 0,
        observations_stored: int = 0, feed_timestamp_utc: str | None = None,
        error_message: str | None = None,
    ) -> None:
        if status not in {"completed", "partial", "failed"}:
            raise ValueError("status must be completed, partial or failed")
        self.execute(
            """UPDATE collection_runs SET ended_at_utc=?, status=?,
               requests_made=?, requests_succeeded=?, observations_received=?,
               observations_stored=?, feed_timestamp_utc=?, error_message=?
               WHERE run_id=?""",
            (utc_now(), status, requests_made, requests_succeeded,
             observations_received, observations_stored, feed_timestamp_utc,
             error_message, run_id),
        )

    def add_vehicle_observation(self, observation: Mapping[str, Any]) -> int:
        payload = dict(observation)
        payload.setdefault("route_id", "T410")
        if payload["route_id"] != "T410":
            raise ValueError("Only route T410 may be stored in this deployment database")
        if "collected_at_utc" not in payload or "raw_json" not in payload:
            raise ValueError("collected_at_utc and raw_json are required")
        if not isinstance(payload["raw_json"], str):
            payload["raw_json"] = self._json(payload["raw_json"])
        return self.insert("vehicle_observations", payload)

    def add_forecast_steps(self, forecast_id: str, steps: Iterable[Mapping[str, Any]]) -> int:
        rows = []
        for step in steps:
            row = dict(step)
            row["forecast_id"] = forecast_id
            rows.append(row)
        return self.insert_many("forecast_steps", rows)

    def health_check(self) -> dict[str, Any]:
        with self.connection() as conn:
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            foreign_keys = conn.execute("PRAGMA foreign_key_check").fetchall()
            version = conn.execute(
                "SELECT value FROM schema_metadata WHERE key='schema_version'"
            ).fetchone()
            tables = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchone()[0]
            observations = conn.execute(
                "SELECT COUNT(*) FROM vehicle_observations"
            ).fetchone()[0]
        return {
            "database_path": str(self.db_path),
            "integrity": integrity,
            "foreign_key_violations": len(foreign_keys),
            "schema_version": version[0] if version else None,
            "table_count": tables,
            "vehicle_observation_count": observations,
            "ok": integrity == "ok" and not foreign_keys,
        }


if __name__ == "__main__":
    db = TransitDatabase()
    print(json.dumps(db.health_check(), indent=2))
