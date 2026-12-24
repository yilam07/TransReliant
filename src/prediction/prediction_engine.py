from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DB_PATH  # noqa: E402
from src.prediction.live_feature_processor import (  # noqa: E402
    MATCHER_VERSION,
    ROUTE_ID,
    _latest_usable_operational_row,
    _static_schedule_for_trip,
    build_live_feature_row,
)
from src.prediction.model_loader import load_model  # noqa: E402


MODEL_VERSION = "T410_HGBR_DELAY_V1"


def _parse_gtfs_datetime(service_date: date, value: Any) -> datetime | None:
    if value is None or pd.isna(value):
        return None
    parts = str(value).strip().split(":")
    if len(parts) != 3:
        parsed = pd.to_datetime(value, errors="coerce")
        return None if pd.isna(parsed) else parsed.to_pydatetime()
    try:
        hours, minutes, seconds = map(int, parts)
        if hours < 0 or not (0 <= minutes < 60 and 0 <= seconds < 60):
            return None
        return datetime.combine(service_date, datetime.min.time()) + timedelta(
            hours=hours, minutes=minutes, seconds=seconds
        )
    except (TypeError, ValueError):
        return None


def _bearing_degrees(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1_r, lat2_r = np.radians([lat1, lat2])
    dlon = np.radians(lon2 - lon1)
    x = np.sin(dlon) * np.cos(lat2_r)
    y = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
    return float((np.degrees(np.arctan2(x, y)) + 360) % 360)


def _time_features(timestamp: datetime) -> dict[str, float | int]:
    # Use integer hour and weekday, cyclical encodings,
    # and peak hours 07:00-09:59 / 17:00-19:59.
    hour = timestamp.hour
    dow = timestamp.weekday()
    return {
        "hour": hour,
        "day_of_week": dow,
        "is_weekend": int(dow >= 5),
        "peak_hour": int((7 <= hour < 10) or (17 <= hour < 20)),
        "hour_sin": float(np.sin(2 * np.pi * hour / 24)),
        "hour_cos": float(np.cos(2 * np.pi * hour / 24)),
        "day_of_week_sin": float(np.sin(2 * np.pi * dow / 7)),
        "day_of_week_cos": float(np.cos(2 * np.pi * dow / 7)),
    }


def _get_prediction_schedule_context(
    db_path: str | Path = DB_PATH,
) -> tuple[dict[str, Any], datetime, int]:
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        operational = _latest_usable_operational_row(conn)
        service_date = date.fromisoformat(str(operational["collection_date"])[:10])
        trip_id = str(operational["trip_id"])
        sequence = int(operational["stop_sequence"])
        feed_version, scheduled_current, _scheduled_next = _static_schedule_for_trip(
            conn, trip_id, sequence, service_date
        )
        metadata = {
            "operational_id": operational["operational_id"],
            "source_observation_id": operational["source_observation_id"],
            "gps_row_id": operational["gps_row_id"],
            "trip_id": trip_id,
            "vehicle_id": operational["vehicle_id"],
            "collection_date": service_date.isoformat(),
            "current_stop_id": operational["stop_id"],
            "current_stop_name": operational["stop_name"],
            "current_stop_sequence": sequence,
            "gps_time_local": operational["gps_time_local"],
            "collection_time_local": operational["collection_time_local"],
            "current_stop_delay_min": float(operational["delay_min"]),
            "latitude": operational["latitude"],
            "longitude": operational["longitude"],
            "matcher_version": MATCHER_VERSION,
            "route": ROUTE_ID,
        }
        if scheduled_current is None:
            raise RuntimeError("Could not resolve the current stop's scheduled arrival.")
        return metadata, scheduled_current, int(feed_version)
    finally:
        conn.close()


def _check_context_matches_features(metadata: dict[str, Any], features: pd.DataFrame) -> None:
    row = features.iloc[0]
    checks = {
        "current_stop_sequence": int(row["current_stop_sequence"]) == int(metadata["current_stop_sequence"]),
        "current_stop_delay_min": abs(float(row["current_stop_delay_min"]) - float(metadata["current_stop_delay_min"])) < 1e-8,
    }
    if metadata["latitude"] is not None and pd.notna(row["current_latitude"]):
        checks["current_latitude"] = abs(float(row["current_latitude"]) - float(metadata["latitude"])) < 1e-8
    if metadata["longitude"] is not None and pd.notna(row["current_longitude"]):
        checks["current_longitude"] = abs(float(row["current_longitude"]) - float(metadata["longitude"])) < 1e-8
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            "The live operational row changed while preparing the forecast "
            f"(mismatched fields: {', '.join(failed)}). Run it again."
        )


def _load_remaining_schedule(
    db_path: str | Path, trip_id: str, feed_version: int, origin_sequence: int,
) -> pd.DataFrame:
    conn = sqlite3.connect(str(db_path), timeout=30)
    try:
        rows = conn.execute(
            """SELECT st.stop_sequence, st.stop_id, st.arrival_time,
                      s.stop_name, s.latitude, s.longitude
               FROM static_stop_times AS st
               JOIN static_stops AS s
                 ON s.feed_version_id = st.feed_version_id
                AND s.stop_id = st.stop_id
               WHERE st.feed_version_id = ? AND st.trip_id = ?
                 AND CAST(st.stop_sequence AS INTEGER) > ?
               ORDER BY CAST(st.stop_sequence AS INTEGER)""",
            (feed_version, trip_id, origin_sequence),
        ).fetchall()
    finally:
        conn.close()
    schedule = pd.DataFrame(rows, columns=[
        "stop_sequence", "stop_id", "arrival_time", "stop_name", "stop_lat", "stop_lon"
    ])
    if schedule.empty:
        raise RuntimeError(
            f"No downstream static schedule rows for trip={trip_id}, "
            f"feed_version={feed_version}, after sequence={origin_sequence}."
        )
    schedule["stop_sequence"] = pd.to_numeric(schedule["stop_sequence"], errors="coerce")
    schedule["stop_lat"] = pd.to_numeric(schedule["stop_lat"], errors="coerce")
    schedule["stop_lon"] = pd.to_numeric(schedule["stop_lon"], errors="coerce")
    schedule = schedule.dropna(subset=["stop_sequence", "arrival_time", "stop_lat", "stop_lon"])
    schedule["stop_sequence"] = schedule["stop_sequence"].astype(int)
    return schedule


def _active_model_version(db_path: str | Path, fallback: str | None = None) -> str:
    conn = sqlite3.connect(str(db_path), timeout=30)
    try:
        row = conn.execute(
            """SELECT model_version
               FROM model_versions
               WHERE model_version = ? AND is_active = 1""",
            (MODEL_VERSION,),
        ).fetchone()
        if not row:
            raise RuntimeError(
                f"Required model version {MODEL_VERSION!r} is not registered "
                "and active in model_versions. Register the existing trained "
                "model before saving forecasts."
            )
        return str(row[0])
    finally:
        conn.close()


def predict_next_stop(
    db_path: str | Path = DB_PATH,
    *, fetch_weather: bool = True, print_summary: bool = True,
) -> dict[str, Any]:
    features = build_live_feature_row(db_path=db_path, fetch_weather=fetch_weather, print_summary=False)
    if not isinstance(features, pd.DataFrame) or len(features) != 1:
        raise TypeError("Live feature processor must return a one-row pandas DataFrame.")
    model_bundle = load_model()
    expected = list(model_bundle.features)
    if list(features.columns) != expected:
        raise ValueError(f"Live feature columns do not match model schema. Live={list(features.columns)}; Model={expected}")
    metadata, scheduled_next_arrival, _feed_version = _get_prediction_schedule_context(db_path)
    _check_context_matches_features(metadata, features)
    prediction = model_bundle.model.predict(features)
    if len(prediction) != 1:
        raise RuntimeError(f"Expected one prediction, received {len(prediction)}.")
    predicted_delay_min = float(prediction[0])
    predicted_arrival = scheduled_next_arrival + timedelta(minutes=predicted_delay_min)
    result = {
        **metadata, "model_name": model_bundle.model_name, "model_target": model_bundle.target,
        "scheduled_next_arrival_local": scheduled_next_arrival,
        "predicted_next_stop_delay_min": predicted_delay_min,
        "predicted_next_stop_arrival_local": predicted_arrival,
        "prediction_horizon": "immediately following scheduled stop", "feature_count": len(expected),
    }
    if print_summary:
        print("T410 next-stop prediction completed.")
        print(f"Route               : {result['route']}")
        print(f"Trip ID             : {result['trip_id']}")
        print(f"Vehicle ID          : {result['vehicle_id']}")
        print(f"Current stop        : {result['current_stop_name']} ({result['current_stop_sequence']})")
        print(f"Current stop delay  : {result['current_stop_delay_min']:.2f} min")
        print(f"Scheduled next stop : {scheduled_next_arrival:%Y-%m-%d %H:%M:%S}")
        print(f"Predicted delay     : {predicted_delay_min:+.2f} min")
        print(f"Predicted arrival   : {predicted_arrival:%Y-%m-%d %H:%M:%S}")
        print(f"Model               : {model_bundle.model_name}")
        print(f"Features            : {len(expected)} (schema validated)")
        print("Forecast horizon    : One stop ahead")
        print("Note: predicted delay is relative to scheduled arrival; this is an estimate, not a confirmed arrival.")
    return result


def predict_recursive_forecast(
    db_path: str | Path = DB_PATH,
    *, fetch_weather: bool = True, save: bool = False, print_summary: bool = True,
) -> dict[str, Any]:
    features = build_live_feature_row(db_path=db_path, fetch_weather=fetch_weather, print_summary=False)
    if not isinstance(features, pd.DataFrame) or len(features) != 1:
        raise TypeError("Live feature processor must return a one-row pandas DataFrame.")
    model_bundle = load_model()
    expected = list(model_bundle.features)
    if list(features.columns) != expected:
        raise ValueError(f"Live feature columns do not match model schema. Live={list(features.columns)}; Model={expected}")

    metadata, origin_scheduled, feed_version = _get_prediction_schedule_context(db_path)
    _check_context_matches_features(metadata, features)
    origin = features.iloc[0]
    service_date = date.fromisoformat(metadata["collection_date"])
    origin_time = pd.to_datetime(metadata["gps_time_local"], errors="coerce")
    if pd.isna(origin_time):
        origin_time = pd.to_datetime(metadata["collection_time_local"], errors="coerce")
    if pd.isna(origin_time):
        raise RuntimeError("Latest operational row has no valid GPS/collection timestamp.")
    origin_time = origin_time.to_pydatetime()

    schedule = _load_remaining_schedule(
        db_path, metadata["trip_id"], feed_version, metadata["current_stop_sequence"]
    )
    current_sequence = int(metadata["current_stop_sequence"])
    current_scheduled_time = origin_scheduled
    current_time = origin_time
    current_delay = float(origin["current_stop_delay_min"])
    current_lat = float(origin["current_latitude"])
    current_lon = float(origin["current_longitude"])
    speed = float(origin["vehicle_speed"]) if pd.notna(origin["vehicle_speed"]) else 0.0
    rainfall = float(origin["rainfall"]) if pd.notna(origin["rainfall"]) else np.nan
    weather = origin["weather_category"]
    public_holiday = int(origin["public_holiday"]) if pd.notna(origin["public_holiday"]) else 0
    school_holiday = int(origin["school_holiday"]) if pd.notna(origin["school_holiday"]) else 0

    model_version = _active_model_version(db_path)
    origin_token = metadata["source_observation_id"]
    forecast_id = None
    rows: list[dict[str, Any]] = []
    previous_lat, previous_lon = current_lat, current_lon

    for horizon, stop in enumerate(schedule.itertuples(index=False), start=1):
        next_sequence = int(stop.stop_sequence)
        next_scheduled = _parse_gtfs_datetime(service_date, stop.arrival_time)
        if next_scheduled is None or next_scheduled <= current_scheduled_time:
            continue
        interval_min = (next_scheduled - current_scheduled_time).total_seconds() / 60.0
        if interval_min <= 0:
            continue
        next_lat, next_lon = float(stop.stop_lat), float(stop.stop_lon)
        bearing = _bearing_degrees(previous_lat, previous_lon, next_lat, next_lon)
        feature_row = {
            "current_latitude": current_lat,
            "current_longitude": current_lon,
            "vehicle_speed": speed,
            "bearing_sin": float(np.sin(np.radians(bearing))),
            "bearing_cos": float(np.cos(np.radians(bearing))),
            "current_stop_sequence": current_sequence,
            "scheduled_travel_time_to_next_min": interval_min,
            "current_stop_delay_min": current_delay,
            "public_holiday": public_holiday,
            "school_holiday": school_holiday,
            "rainfall": rainfall,
            "weather_category": weather,
        }
        feature_row.update(_time_features(current_time))
        X_next = pd.DataFrame([feature_row], columns=expected)
        predicted_delay = float(model_bundle.model.predict(X_next)[0])
        predicted_arrival = next_scheduled + timedelta(minutes=predicted_delay)
        assumptions = {
            "recursive": True,
            "origin_stop_sequence": int(metadata["current_stop_sequence"]),
            "forecast_horizon": horizon,
            "vehicle_speed_held_constant": True,
            "rainfall_held_constant": True,
            "weather_category_held_constant": True,
            "holiday_flags_held_constant": True,
            "future_coordinates_source": "scheduled_static_stop_coordinates",
            "bearing_source": "bearing_between_consecutive_scheduled_stops",
            "current_delay_source": "origin_observed_delay_then_previous_predicted_delay",
            "future_actuals_used_as_inputs": False,
        }
        rows.append({
            "forecast_horizon": horizon,
            "stop_id": str(stop.stop_id),
            "stop_name": str(stop.stop_name) if stop.stop_name is not None else str(stop.stop_id),
            "stop_sequence": next_sequence,
            "scheduled_arrival_local": next_scheduled,
            "predicted_arrival_local": predicted_arrival,
            "predicted_delay_min": predicted_delay,
            "recursive_assumptions_json": json.dumps(assumptions, separators=(",", ":")),
        })
        # Recursive update: use predictions only after the origin.
        current_sequence = next_sequence
        current_scheduled_time = next_scheduled
        current_delay = predicted_delay
        current_time = predicted_arrival
        current_lat, current_lon = next_lat, next_lon
        previous_lat, previous_lon = next_lat, next_lon

    if not rows:
        raise RuntimeError("No downstream scheduled stops could be forecast from the current origin.")

    snapshot_metadata = {
        "workflow": "live rolling-origin recursive forecast",
        "route_id": ROUTE_ID,
        "feed_version_id": feed_version,
        "matcher_version": MATCHER_VERSION,
        "model_name": getattr(model_bundle, "model_name", None),
        "model_target": getattr(model_bundle, "target", None),
        "feature_count": len(expected),
        "feature_names": expected,
        "origin_operational_id": metadata["operational_id"],
        "origin_source_observation_id": origin_token,
        "origin_gps_row_id": metadata["gps_row_id"],
        "origin_gps_time_local": str(origin_time),
        "origin_stop_id": metadata["current_stop_id"],
        "origin_stop_name": metadata["current_stop_name"],
        "origin_stop_sequence": metadata["current_stop_sequence"],
        "recursive_assumptions": "Latest observed speed, rainfall, weather and holiday flags held constant; future coordinates use scheduled stop coordinates.",
        "future_actual_values_used_as_recursive_inputs": False,
        "new_observation_restarts_forecast": True,
    }

    already_exists = False
    if save:
        conn = sqlite3.connect(str(db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            conn.execute("BEGIN IMMEDIATE")
            if origin_token is not None:
                existing = conn.execute(
                    """SELECT forecast_id FROM forecasts
                       WHERE origin_observation_id = ? AND model_version = ?
                         AND forecast_type = 'recursive_live'
                       ORDER BY forecast_id DESC LIMIT 1""",
                    (origin_token, model_version),
                ).fetchone()
                if existing:
                    already_exists = True
                    forecast_id = str(existing["forecast_id"])
            if not already_exists:
                forecast_id = f"T410_{uuid.uuid4().hex}"
                conn.execute(
                    """INSERT INTO forecasts (
                           forecast_id, created_at_utc, origin_time_local,
                           collection_date, trip_id, vehicle_id, route_id,
                           origin_stop_id, origin_stop_sequence,
                           origin_observation_id, origin_feature_id,
                           model_version, forecast_type, status, metadata_json
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        forecast_id,
                        datetime.utcnow().isoformat(timespec="seconds"),
                        origin_time.isoformat(timespec="seconds"),
                        metadata["collection_date"], metadata["trip_id"],
                        metadata["vehicle_id"], ROUTE_ID, metadata["current_stop_id"],
                        metadata["current_stop_sequence"], origin_token, None,
                        model_version, "recursive_live", "completed",
                        json.dumps(snapshot_metadata, default=str),
                    ),
                )
                conn.executemany(
                    """INSERT INTO forecast_steps (
                           forecast_id, forecast_horizon, stop_id, stop_name,
                           stop_sequence, scheduled_arrival_local,
                           predicted_arrival_local, actual_arrival_local,
                           predicted_delay_min, actual_delay_min,
                           recursive_assumptions_json
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL, ?)""",
                    [(
                        forecast_id, row["forecast_horizon"], row["stop_id"],
                        row["stop_name"], row["stop_sequence"],
                        row["scheduled_arrival_local"].isoformat(timespec="seconds"),
                        row["predicted_arrival_local"].isoformat(timespec="seconds"),
                        row["predicted_delay_min"], row["recursive_assumptions_json"],
                    ) for row in rows],
                )
            # Validate the snapshot before committing the transaction.
            parent = conn.execute(
                "SELECT forecast_id, model_version FROM forecasts WHERE forecast_id = ?",
                (forecast_id,),
            ).fetchone()
            child_count = conn.execute(
                "SELECT COUNT(*) FROM forecast_steps WHERE forecast_id = ?",
                (forecast_id,),
            ).fetchone()[0]
            fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
            expected_children = len(rows) if not already_exists else child_count
            if parent is None or child_count != expected_children or child_count == 0 or fk_violations:
                raise RuntimeError(
                    "Forecast persistence validation failed: "
                    f"parent={tuple(parent) if parent else None}, "
                    f"children={child_count} (expected {expected_children}), "
                    f"foreign_key_violations={len(fk_violations)}"
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    result = {
        "forecast_id": forecast_id,
        "already_exists": already_exists,
        "saved": bool(save and not already_exists),
        "dry_run": not save,
        "model_version": model_version,
        "origin": metadata,
        "origin_time_local": origin_time,
        "forecast_stop_count": len(rows),
        "forecast_rows": rows,
    }
    if print_summary:
        print("T410 recursive forecast prepared." if not save else "T410 recursive forecast processed.")
        print(f"Route               : {ROUTE_ID}")
        print(f"Trip ID             : {metadata['trip_id']}")
        print(f"Vehicle ID          : {metadata['vehicle_id']}")
        print(f"Origin stop         : {metadata['current_stop_name']} ({metadata['current_stop_sequence']})")
        print(f"Origin time         : {origin_time:%Y-%m-%d %H:%M:%S}")
        print(f"Model version       : {model_version}")
        print(f"Forecast stops      : {len(rows)}")
        print(f"First predicted stop: {rows[0]['stop_name']} at {rows[0]['predicted_arrival_local']:%Y-%m-%d %H:%M:%S}")
        print(f"Last predicted stop : {rows[-1]['stop_name']} at {rows[-1]['predicted_arrival_local']:%Y-%m-%d %H:%M:%S}")
        if save and already_exists:
            print(f"Existing snapshot   : {forecast_id} (not duplicated)")
        elif save:
            print(f"Saved forecast ID   : {forecast_id}")
            print("Database writes     : forecasts + forecast_steps (transaction committed)")
        else:
            print("DRY RUN             : database was not modified. Use --save to persist this snapshot.")
        print("Future actual values: not used as recursive model inputs.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate live T410 next-stop or recursive delay forecasts.")
    parser.add_argument("--db-path", default=str(DB_PATH), help="SQLite database path.")
    parser.add_argument("--no-weather", action="store_true", help="Skip live weather lookup.")
    parser.add_argument("--recursive", action="store_true", help="Forecast all remaining scheduled stops recursively.")
    parser.add_argument("--save", action="store_true", help="Persist a recursive snapshot; only valid with --recursive.")
    parser.add_argument("--dry-run", action="store_true", help="Explicitly request a non-mutating recursive forecast preview.")
    args = parser.parse_args()
    if args.save and not args.recursive:
        parser.error("--save requires --recursive.")
    if args.dry_run and not args.recursive:
        parser.error("--dry-run requires --recursive.")
    if args.recursive:
        predict_recursive_forecast(
            db_path=args.db_path, fetch_weather=not args.no_weather,
            save=args.save, print_summary=True,
        )
    else:
        predict_next_stop(db_path=args.db_path, fetch_weather=not args.no_weather, print_summary=True)


if __name__ == "__main__":
    main()
