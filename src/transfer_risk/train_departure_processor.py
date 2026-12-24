from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DB_PATH, PROCESSED_DIR  # noqa: E402

STATION_STOP_ID = "KG26"
RAIL_ROUTE_ID = "KGL"
TIMEZONE_NAME = "Asia/Kuala_Lumpur"
SOURCE_NOTE = (
    "GTFS frequency-derived nominal timetable; "
    "GTFS frequencies exact_times is absent/default 0; "
    "station arrival uses first-stop offset and departure adds GTFS station dwell; "
    "not live or independently confirmed train departure times."
)

def locate_export(filename: str, explicit: Optional[str] = None) -> Path:
    """Locate a generated timetable export in the processed data directory."""
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Specified input file does not exist: {path}")
        return path

    path = Path(PROCESSED_DIR) / filename

    if path.is_file():
        return path

    raise FileNotFoundError(
        f"Required timetable file not found: {filename}\n"
        f"Expected location: {path}"
    )


def gtfs_time_to_seconds(value: object) -> float:
    """Parse GTFS HH:MM:SS, including hours >= 24."""
    if pd.isna(value):
        return float("nan")
    parts = str(value).strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid GTFS time value: {value!r}")
    hours, minutes, seconds = map(int, parts)
    if minutes not in range(60) or seconds not in range(60) or hours < 0:
        raise ValueError(f"Invalid GTFS time value: {value!r}")
    return float(hours * 3600 + minutes * 60 + seconds)


def load_and_prepare(
    dated_path: Path,
    offsets_path: Path,
    *,
    start_date: str = "2026-09-28",
    end_date: str = "2026-12-31",
) -> pd.DataFrame:
    dated = pd.read_csv(dated_path, dtype={"trip_id_template": "string", "service_id": "string"})
    offsets = pd.read_csv(offsets_path, dtype={"trip_id": "string"})

    required_dated = [
        "service_date", "trip_id_template", "direction_id",
        "target_arrival_datetime_nominal", "headway_minutes",
        "service_id", "trip_headsign"
    ]
    required_offsets = [
        "trip_id", "target_arrival_template", "target_departure_template"
    ]
    missing_dated = [c for c in required_dated if c not in dated.columns]
    missing_offsets = [c for c in required_offsets if c not in offsets.columns]
    if missing_dated:
        raise KeyError(f"Dated timetable is missing required columns: {missing_dated}")
    if missing_offsets:
        raise KeyError(f"Station offsets are missing required columns: {missing_offsets}")

    dated["trip_id_template"] = dated["trip_id_template"].astype("string").str.strip()
    dated["service_id"] = dated["service_id"].astype("string").str.strip()
    dated["direction_id"] = pd.to_numeric(dated["direction_id"], errors="coerce")
    dated["service_date"] = pd.to_datetime(dated["service_date"], errors="coerce").dt.date
    dated["nominal_arrival"] = pd.to_datetime(
        dated["target_arrival_datetime_nominal"], errors="coerce"
    )

    offsets["trip_id"] = offsets["trip_id"].astype("string").str.strip()
    if "station_dwell_seconds" in offsets.columns:
        offsets["station_dwell_seconds"] = pd.to_numeric(
            offsets["station_dwell_seconds"], errors="coerce"
        )
    else:
        offsets["station_dwell_seconds"] = (
            offsets["target_departure_template"].apply(gtfs_time_to_seconds)
            - offsets["target_arrival_template"].apply(gtfs_time_to_seconds)
        )

    if (offsets["station_dwell_seconds"].dropna() < 0).any():
        raise ValueError("Station offsets contain negative station dwell times.")
    dwell_lookup = (
        offsets.dropna(subset=["trip_id", "station_dwell_seconds"])
        .drop_duplicates("trip_id")
        .set_index("trip_id")["station_dwell_seconds"]
    )

    dated["station_dwell_seconds"] = dated["trip_id_template"].map(dwell_lookup)
    dated["headway_minutes"] = pd.to_numeric(dated["headway_minutes"], errors="coerce")

    prepared = dated.dropna(subset=[
        "service_date", "trip_id_template", "direction_id",
        "nominal_arrival", "station_dwell_seconds", "headway_minutes"
    ]).copy()

    start_bound = pd.to_datetime(start_date, errors="raise").date()
    end_bound = pd.to_datetime(end_date, errors="raise").date()
    if end_bound < start_bound:
        raise ValueError("end_date must be on or after start_date.")

    prepared = prepared[
        prepared["service_date"].between(start_bound, end_bound)
    ].copy()
    if prepared.empty:
        raise ValueError(
            f"No timetable opportunities found between {start_bound} and {end_bound}."
        )

    prepared["direction_id"] = prepared["direction_id"].astype(int)
    prepared["nominal_departure"] = (
        prepared["nominal_arrival"]
        + pd.to_timedelta(prepared["station_dwell_seconds"], unit="s")
    )

    if prepared.empty:
        raise ValueError(
            "No valid dated train departures remain after matching trip templates "
            "to the station dwell offsets."
        )
    if (prepared["headway_minutes"] <= 0).any():
        raise ValueError("Non-positive headway found in nominal MRT timetable.")

    # One departure opportunity per service date, direction and nominal departure.
    prepared = prepared.sort_values(
        ["service_date", "direction_id", "nominal_departure"]
    ).drop_duplicates(
        ["service_date", "direction_id", "nominal_departure"], keep="first"
    )

    prepared["nominal_arrival_local"] = prepared["nominal_arrival"].dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    prepared["nominal_departure_local"] = prepared["nominal_departure"].dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    prepared["service_date_db"] = prepared["service_date"].astype(str)
    prepared["trip_id_template"] = prepared["trip_id_template"].astype(str)
    prepared["service_id"] = prepared["service_id"].astype("string")

    return prepared


def import_departures(
    db_path: str | Path,
    prepared: pd.DataFrame,
    *,
    dry_run: bool = False,
) -> int:
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")

    sql = """
        INSERT INTO rail_departure_opportunities (
            service_date, station_stop_id, route_id, direction_id,
            trip_id_template, service_id, trip_headsign,
            nominal_arrival_local, nominal_departure_local,
            timezone_name, headway_minutes, station_dwell_seconds,
            timetable_version_id, source_note
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
        ON CONFLICT(service_date, station_stop_id, direction_id, nominal_departure_local)
        DO UPDATE SET
            route_id = excluded.route_id,
            trip_id_template = excluded.trip_id_template,
            service_id = excluded.service_id,
            trip_headsign = excluded.trip_headsign,
            nominal_arrival_local = excluded.nominal_arrival_local,
            timezone_name = excluded.timezone_name,
            headway_minutes = excluded.headway_minutes,
            station_dwell_seconds = excluded.station_dwell_seconds,
            timetable_version_id = NULL,
            source_note = excluded.source_note
    """

    rows = []
    for row in prepared.itertuples(index=False):
        rows.append((
            row.service_date_db,
            STATION_STOP_ID,
            RAIL_ROUTE_ID,
            int(row.direction_id),
            row.trip_id_template,
            None if pd.isna(row.service_id) else str(row.service_id),
            None if pd.isna(row.trip_headsign) else str(row.trip_headsign),
            row.nominal_arrival_local,
            row.nominal_departure_local,
            TIMEZONE_NAME,
            float(row.headway_minutes),
            float(row.station_dwell_seconds),
            SOURCE_NOTE,
        ))

    if dry_run:
        return len(rows)

    conn = sqlite3.connect(str(db_path), timeout=30)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE")
        conn.executemany(sql, rows)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import nominal MRT departures into the T410 database."
    )
    parser.add_argument("--db-path", default=str(DB_PATH))
    parser.add_argument("--dated-timetable", default=None)
    parser.add_argument("--station-offsets", default=None)
    parser.add_argument(
        "--start-date",
        default="2026-09-28",
        help="First service date to import (default: 2026-09-28, calibration start).",
    )
    parser.add_argument(
        "--end-date",
        default="2026-12-31",
        help="Last service date to import (default: 2026-12-31, GTFS calendar end).",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    dated_path = locate_export(
        "mrt_taman_connaught_dated_nominal_timetable.csv",
        args.dated_timetable,
    )
    offsets_path = locate_export(
        "mrt_taman_connaught_station_offsets.csv",
        args.station_offsets,
    )

    print("Dated nominal MRT timetable:", dated_path)
    print("MRT station offsets:", offsets_path)
    print("Database:", Path(args.db_path).resolve())

    prepared = load_and_prepare(
        dated_path,
        offsets_path,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    print("Import date window:", args.start_date, "to", args.end_date)
    print("Valid nominal departure opportunities:", len(prepared))
    print("Service dates:", prepared["service_date_db"].min(), "to",
          prepared["service_date_db"].max())
    print("Directions:", sorted(prepared["direction_id"].unique().tolist()))
    print("Station dwell seconds:",
          sorted(prepared["station_dwell_seconds"].dropna().unique().tolist()))

    count = import_departures(args.db_path, prepared, dry_run=args.dry_run)
    if args.dry_run:
        print(f"DRY RUN: {count} rows validated; database was not modified.")
    else:
        print(f"Imported/upserted {count} nominal train departure opportunities.")
        print("Table: rail_departure_opportunities")
        print("Station: KG26 | Route: KGL")
        print("Train times are nominal frequency-derived estimates, not live departures.")


if __name__ == "__main__":
    main()
