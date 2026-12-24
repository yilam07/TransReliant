from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DB_PATH, PROCESSED_DIR  # noqa: E402


CURRENT_EXPERIMENT_VERSION = "F_live_causal_v2"
RELIABILITY_METHODS = {"gps_observed"}


def connect_readonly(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def _attach_weather_and_calendar(
    frame: pd.DataFrame, conn: sqlite3.Connection
) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = frame.copy()
    out["weather_hour_local"] = pd.NaT
    gps_ts = pd.to_datetime(out["gps_time"], errors="coerce")
    collection_ts = pd.to_datetime(out["collection_time"], errors="coerce")
    event_ts = gps_ts.fillna(collection_ts)
    out["weather_hour_local"] = event_ts.dt.floor("h")

    weather_meta = {"weather_table_available": False, "weather_rows_joined": 0}
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )}
    if "weather_observations" in tables:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(weather_observations)")}
        required = {"observed_at_local", "weather_category"}
        if required.issubset(cols):
            select_cols = ["observed_at_local", "weather_category"]
            for c in ("precipitation_mm", "rain_mm", "source", "fetched_at_utc", "location_key"):
                if c in cols:
                    select_cols.append(c)
            weather = pd.read_sql_query(
                f"SELECT {', '.join(select_cols)} FROM weather_observations",
                conn,
            )
            if "location_key" in weather and weather["location_key"].notna().any():
                preferred_location = weather["location_key"].astype(str).eq("T410_KL_REFERENCE")
                if preferred_location.any():
                    weather = weather.loc[preferred_location].copy()
            if not weather.empty:
                weather["weather_hour_local"] = pd.to_datetime(
                    weather["observed_at_local"], errors="coerce"
                ).dt.floor("h")
                # Normalise source labels, preserving provenance in the output.
                if "source" not in weather:
                    weather["source"] = "unknown"
                weather["_source_priority"] = weather["source"].astype(str).str.lower().map(
                    lambda s: 0 if "archive" in s else 1
                )
                weather = weather.sort_values(
                    ["_source_priority"] + (["fetched_at_utc"] if "fetched_at_utc" in weather else []),
                    ascending=[True] + ([False] if "fetched_at_utc" in weather else []),
                ).drop_duplicates("weather_hour_local", keep="first")
                rain_col = "precipitation_mm" if "precipitation_mm" in weather else (
                    "rain_mm" if "rain_mm" in weather else None
                )
                rename = {"weather_category": "weather_category", "source": "weather_source"}
                if rain_col:
                    rename[rain_col] = "rainfall_mm"
                if "fetched_at_utc" in weather:
                    rename["fetched_at_utc"] = "weather_fetched_at_utc"
                weather = weather.rename(columns=rename)
                keep = ["weather_hour_local", "weather_category", "weather_source"]
                if "rainfall_mm" in weather:
                    keep.append("rainfall_mm")
                if "weather_fetched_at_utc" in weather:
                    keep.append("weather_fetched_at_utc")
                weather = weather[keep]
                out = out.merge(weather, on="weather_hour_local", how="left", validate="many_to_one")
                weather_meta["weather_table_available"] = True
                weather_meta["weather_rows_joined"] = int(out["weather_category"].notna().sum())

    for c, default in {
        "weather_category": np.nan, "rainfall_mm": np.nan,
        "weather_source": pd.NA, "weather_fetched_at_utc": pd.NA,
    }.items():
        if c not in out:
            out[c] = default

    # Calendar flags are independent of weather and are joined by service date.
    out["calendar_date"] = pd.to_datetime(out["collection_date"], errors="coerce").dt.date
    out["public_holiday"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out["school_holiday"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out["public_holiday_name"] = pd.NA
    out["school_holiday_name"] = pd.NA
    calendar_meta = {"calendar_table_available": False, "calendar_rows_matched": 0}

    
    if "calendar_reference" in tables:
        cal = pd.read_sql_query(
            """SELECT calendar_type, start_date, end_date, is_holiday, description
               FROM calendar_reference""",
            conn,
        )
        calendar_meta["calendar_table_available"] = True

        if not cal.empty:
            cal["start_date"] = pd.to_datetime(
                cal["start_date"], errors="coerce"
            ).dt.date
            cal["end_date"] = pd.to_datetime(
                cal["end_date"], errors="coerce"
            ).dt.date

            cal["calendar_type_norm"] = (
                cal["calendar_type"].astype(str).str.lower().str.strip()
            )
            cal["is_holiday"] = pd.to_numeric(
                cal["is_holiday"], errors="coerce"
            )

            public_rows = cal[
                cal["calendar_type_norm"].eq("public_holiday")
                & cal["is_holiday"].eq(1)
            ]

            school_rows = cal[
                cal["calendar_type_norm"].eq("school_holiday")
                & cal["is_holiday"].eq(1)
            ]

            public_coverage = cal[
                cal["calendar_type_norm"].eq("public_holiday_coverage")
                & cal["is_holiday"].eq(0)
            ]

            school_coverage = cal[
                cal["calendar_type_norm"].eq("school_holiday_coverage")
                & cal["is_holiday"].eq(0)
            ]

            def apply_calendar(
                holiday_rows: pd.DataFrame,
                coverage_rows: pd.DataFrame,
                flag_col: str,
                name_col: str,
            ) -> None:
                # Unknown by default.
                out[flag_col] = pd.Series(
                    pd.NA, index=out.index, dtype="Int64"
                )

                # Only dates within confirmed calendar coverage become 0.
                for _, item in coverage_rows.iterrows():
                    if pd.isna(item["start_date"]) or pd.isna(item["end_date"]):
                        continue

                    coverage_mask = out["calendar_date"].between(
                        item["start_date"], item["end_date"]
                    )
                    out.loc[coverage_mask, flag_col] = 0

                # Confirmed holiday dates become 1.
                for _, item in holiday_rows.iterrows():
                    if pd.isna(item["start_date"]) or pd.isna(item["end_date"]):
                        continue

                    holiday_mask = out["calendar_date"].between(
                        item["start_date"], item["end_date"]
                    )
                    out.loc[holiday_mask, flag_col] = 1

                    label = item.get("description")
                    if pd.notna(label) and str(label).strip():
                        out.loc[holiday_mask, name_col] = (
                            out.loc[holiday_mask, name_col].fillna(str(label))
                        )

                calendar_meta["calendar_rows_matched"] += int(
                    out[flag_col].eq(1).sum()
                )

            apply_calendar(
                public_rows,
                public_coverage,
                "public_holiday",
                "public_holiday_name",
            )

            apply_calendar(
                school_rows,
                school_coverage,
                "school_holiday",
                "school_holiday_name",
            )


    # Keep the exact manually defined school-holiday period used in model training.
    # This is an explicit fallback/overlay, not a replacement for calendar_reference.
    manual_school = out["calendar_date"].between(
        pd.Timestamp("2026-08-29").date(), pd.Timestamp("2026-09-06").date()
    )
    known_school = out["school_holiday"].fillna(0).astype(int).eq(1)
    out.loc[manual_school | known_school, "school_holiday"] = 1
    out["school_holiday"] = out["school_holiday"].astype("Int64")

    return out, {**weather_meta, **calendar_meta}


def load_operational_data(db_path: Path = DB_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    with connect_readonly(Path(db_path)) as conn:
        columns = {r[1] for r in conn.execute("PRAGMA table_info(operational_stop_observations)")}
        required = {
            "operational_id", "source_observation_id", "collection_date", "trip_id",
            "vehicle_id", "stop_sequence", "stop_id", "stop_name",
            "scheduled_arrival_local", "collection_time_local", "gps_time_local",
            "actual_arrival_local", "estimated_arrival_local", "delay_min",
            "latitude", "longitude", "speed_mps", "vehicle_bearing", "match_status",
            "experiment_version", "arrival_time_method",
        }
        missing = sorted(required - columns)
        if missing:
            raise RuntimeError(f"operational_stop_observations is missing columns: {missing}")

        # This database is scoped to the T410 system. Keep all matcher versions in
        # the source export so coverage and provenance remain visible.
        query = """
            SELECT
                o.operational_id,
                o.source_observation_id,
                o.collection_date,
                o.trip_id,
                o.vehicle_id,
                o.stop_sequence,
                o.stop_id,
                o.stop_name,
                o.shape_id,
                o.scheduled_arrival_local AS scheduled_arrival,
                o.actual_arrival_local AS actual_arrival,
                o.estimated_arrival_local AS estimated_arrival,
                o.gps_time_local AS gps_time,
                o.collection_time_local AS collection_time,
                o.delay_min,
                o.match_status,
                o.source_observation_id AS gps_row_id,
                o.arrival_time_method,
                o.experiment_version,
                o.latitude,
                o.longitude,
                o.speed_mps,
                o.vehicle_bearing,
                o.distance_m,
                o.cross_track_distance_m,
                o.route_bearing,
                o.bearing_difference_deg,
                o.gps_route_measure,
                o.stop_route_measure,
                o.along_route_difference,
                o.candidate_count,
                o.candidate_score,
                o.geometry_review_flag,
                t.direction_id,
                t.route_id,
                t.service_id
            FROM operational_stop_observations AS o
            LEFT JOIN (
                SELECT trip_id, direction_id, route_id, service_id
                FROM static_trips
                WHERE feed_version_id = (
                    SELECT MAX(v.version_id)
                    FROM static_feed_versions v
                    JOIN static_routes r ON r.feed_version_id = v.version_id
                    WHERE r.route_id = 'T410'
                )
            ) AS t ON t.trip_id = o.trip_id
            ORDER BY o.collection_date, o.trip_id, o.vehicle_id, o.stop_sequence, o.operational_id
        """
        frame = pd.read_sql_query(query, conn)
        frame, context_metadata = _attach_weather_and_calendar(frame, conn)
        status_rows = conn.execute("""
            SELECT experiment_version, match_status, COALESCE(arrival_time_method, '<NULL>') AS arrival_time_method,
                   COUNT(*) AS records
            FROM operational_stop_observations
            GROUP BY experiment_version, match_status, COALESCE(arrival_time_method, '<NULL>')
            ORDER BY experiment_version, match_status, arrival_time_method
        """).fetchall()

    metadata = {
        "database_path": str(db_path),
        "source_table": "operational_stop_observations",
        "source_rule": "No GPS rematching; preserve matcher delay_min and source observation identifiers.",
        "status_counts": [dict(r) for r in status_rows],
        "total_rows": int(len(frame)),
        "context_enrichment": context_metadata,
    }
    return frame, metadata


def build_reliability_source(
    all_rows: pd.DataFrame, experiment_version: str = CURRENT_EXPERIMENT_VERSION
) -> pd.DataFrame:
    """Select current-version GPS-observed arrivals for consistent reliability."""
    matched = all_rows.loc[
        all_rows["match_status"].eq("matched")
        & all_rows["experiment_version"].eq(experiment_version)
    ].copy()
    # The historical reliability assessment uses the GPS-derived arrival proxy. Do not include
    # schedule-offset estimates as if they were observed arrivals.
    method_ok = matched["arrival_time_method"].isin(RELIABILITY_METHODS)
    matched = matched.loc[method_ok].copy()
    matched = matched.loc[
        matched["actual_arrival"].notna()
        & matched["scheduled_arrival"].notna()
        & matched["delay_min"].notna()
    ].copy()

    matched["collection_date"] = pd.to_datetime(matched["collection_date"], errors="coerce").dt.normalize()
    matched["stop_sequence"] = pd.to_numeric(matched["stop_sequence"], errors="coerce")
    matched["delay_min"] = pd.to_numeric(matched["delay_min"], errors="coerce")
    matched = matched.dropna(subset=[
        "collection_date", "trip_id", "stop_sequence", "scheduled_arrival", "actual_arrival", "delay_min"
    ])

    matched["scheduled_arrival_dt"] = pd.to_datetime(matched["scheduled_arrival"], errors="coerce")
    matched["actual_arrival_dt"] = pd.to_datetime(matched["actual_arrival"], errors="coerce")
    matched["gps_time_dt"] = pd.to_datetime(matched["gps_time"], errors="coerce")
    matched["collection_time_dt"] = pd.to_datetime(matched["collection_time"], errors="coerce")
    matched = matched.dropna(subset=["scheduled_arrival_dt", "actual_arrival_dt"])
    return matched


def build_intervals(matched: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return all successive matched intervals and strict adjacent-stop intervals."""
    keys = ["collection_date", "trip_id", "vehicle_id"]
    ordered = matched.sort_values(keys + ["stop_sequence", "gps_time_dt", "operational_id"]).copy()
    grouped = ordered.groupby(keys, dropna=False, sort=False)
    ordered["previous_stop_sequence"] = grouped["stop_sequence"].shift(1)
    ordered["stop_sequence_gap"] = ordered["stop_sequence"] - ordered["previous_stop_sequence"]
    ordered["observed_interval_min"] = grouped["actual_arrival_dt"].diff().dt.total_seconds() / 60
    ordered["scheduled_interval_min"] = grouped["scheduled_arrival_dt"].diff().dt.total_seconds() / 60
    ordered["travel_time_deviation_min"] = ordered["observed_interval_min"] - ordered["scheduled_interval_min"]

    all_successive = ordered.dropna(subset=[
        "observed_interval_min", "scheduled_interval_min", "travel_time_deviation_min"
    ]).copy()
    strict_consecutive = all_successive.loc[
        all_successive["stop_sequence_gap"].eq(1)
        & all_successive["observed_interval_min"].gt(0)
        & all_successive["scheduled_interval_min"].gt(0)
    ].copy()
    return all_successive, strict_consecutive


def build_trip_schedule(matched: pd.DataFrame) -> pd.DataFrame:
    keys = ["collection_date", "trip_id", "vehicle_id"]
    trip_schedule = (
        matched.sort_values(keys + ["stop_sequence"])
        .groupby(keys, dropna=False)
        .head(1)[keys + ["scheduled_arrival_dt"]]
        .rename(columns={"scheduled_arrival_dt": "scheduled_trip_start_dt"})
        .reset_index(drop=True)
    )
    trip_schedule["scheduled_start_hour"] = trip_schedule["scheduled_trip_start_dt"].dt.hour
    trip_schedule["scheduled_period"] = trip_schedule["scheduled_start_hour"].map(
        lambda h: f"{int(h):02d}:00–{(int(h) + 1) % 24:02d}:00" if pd.notna(h) else np.nan
    )
    trip_schedule["day_of_week"] = trip_schedule["collection_date"].dt.day_name()
    return trip_schedule


def build_dataset(
    db_path: Path = DB_PATH, output_dir: Path = PROCESSED_DIR,
    experiment_version: str = CURRENT_EXPERIMENT_VERSION,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows, metadata = load_operational_data(Path(db_path))
    matched = build_reliability_source(all_rows, experiment_version)
    all_successive, strict_consecutive = build_intervals(matched) if not matched.empty else (pd.DataFrame(), pd.DataFrame())
    trip_schedule = build_trip_schedule(matched) if not matched.empty else pd.DataFrame()

    all_path = output_dir / "t410_experiment_f_chronological_operational_dataset.csv"
    reliability_path = output_dir / "t410_reliability_operational_dataset.csv"
    intervals_path = output_dir / "t410_reliability_successive_intervals.csv"
    consecutive_path = output_dir / "t410_reliability_consecutive_intervals.csv"
    trip_schedule_path = output_dir / "t410_reliability_trip_schedule.csv"
    quality_path = output_dir / "t410_historical_dataset_quality_report.json"

    all_rows.to_csv(all_path, index=False)
    matched.to_csv(reliability_path, index=False)
    all_successive.to_csv(intervals_path, index=False)
    strict_consecutive.to_csv(consecutive_path, index=False)
    trip_schedule.to_csv(trip_schedule_path, index=False)

    # Diagnostics only: DB delay_min remains the value used by the analysis.
    if not matched.empty:
        recomputed = (matched["actual_arrival_dt"] - matched["scheduled_arrival_dt"]).dt.total_seconds() / 60
        abs_diff = (matched["delay_min"] - recomputed).abs()
        reused_gps_rows = int(matched["gps_row_id"].dropna().duplicated(keep=False).sum())
        date_min = str(matched["collection_date"].min().date())
        date_max = str(matched["collection_date"].max().date())
    else:
        abs_diff = pd.Series(dtype=float)
        reused_gps_rows = 0
        date_min = date_max = None

    quality = {
        **metadata,
        "matched_rows_in_source": int(all_rows["match_status"].eq("matched").sum()) if not all_rows.empty else 0,
        "reliability_experiment_version": experiment_version,
        "reliability_eligible_rows": int(len(matched)),
        "matched_rows_excluded_from_reliability_source": int((all_rows["match_status"].eq("matched").sum() if not all_rows.empty else 0) - len(matched)),
        "date_range": {"start": date_min, "end": date_max},
        "distinct_collection_dates": int(matched["collection_date"].nunique()) if not matched.empty else 0,
        "distinct_trip_groups": int(matched[["collection_date", "trip_id", "vehicle_id"]].drop_duplicates().shape[0]) if not matched.empty else 0,
        "all_successive_intervals": int(len(all_successive)),
        "strict_consecutive_stop_intervals": int(len(strict_consecutive)),
        "gps_observation_reuse_rows": reused_gps_rows,
        "delay_consistency_abs_difference_median_min": float(abs_diff.median()) if not abs_diff.empty else None,
        "delay_consistency_abs_difference_max_min": float(abs_diff.max()) if not abs_diff.empty else None,
        "methodology_note": f"Reliability uses only matched GPS-observed arrivals from {experiment_version}, with actual_arrival_local populated. Other matcher versions and schedule-offset estimates remain in the full operational export but are excluded from reliability indicators.",
        "outputs": {
            "all_operational": str(all_path),
            "reliability_eligible": str(reliability_path),
            "successive_intervals": str(intervals_path),
            "consecutive_intervals": str(consecutive_path),
            "trip_schedule": str(trip_schedule_path),
        },
    }
    quality_path.write_text(json.dumps(quality, indent=2, default=str), encoding="utf-8")
    return quality


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite database path")
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR, help="Processed output directory")
    parser.add_argument("--experiment-version", default=CURRENT_EXPERIMENT_VERSION, help="Matcher version to include in reliability calculations")
    args = parser.parse_args()
    report = build_dataset(args.db, args.output_dir, args.experiment_version)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
