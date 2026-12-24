from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import sys

# Make project-root config importable when this script is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from gps_matcher import (
    GPSMatcher,
    JOURNEY_COLS,
    MAX_STOP_DISTANCE_M,
    UNMATCHED_STOP_PENALTY,
    W_PROGRESS,
    _backtrack_penalty,
    angular_difference,
    gtfs_time_seconds,
    haversine_distance,
    initial_bearing,
)

from config.settings import DB_PATH, PROCESSED_DIR

LOCAL_TZ = "Asia/Kuala_Lumpur"
T410_STATIC_ROUTE_ID = "30000040"
EXPERIMENT_VERSION = "F_live_causal_v2"
LOOKAHEAD_STOPS = 6
MAX_HISTORY_OBSERVATIONS = 300
POLL_SECONDS = 2.0
PASS_DISTANCE_M = 150.0
AWAY_BEARING_MIN_DEG = 100.0
MIN_AWAY_STEPS = 2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("t410_live_matcher")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_worker_tables(conn: sqlite3.Connection, replay_existing: bool = False) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS gps_matcher_checkpoint (
            checkpoint_id INTEGER PRIMARY KEY CHECK(checkpoint_id = 1),
            last_observation_id INTEGER NOT NULL DEFAULT 0,
            updated_at_utc TEXT NOT NULL
        )
    """)
    existing_max = conn.execute(
        "SELECT COALESCE(MAX(observation_id), 0) FROM vehicle_observations "
        "WHERE route_id='T410'"
    ).fetchone()[0]
    initial_cursor = 0 if replay_existing else int(existing_max)
    conn.execute("""
        INSERT OR IGNORE INTO gps_matcher_checkpoint
            (checkpoint_id, last_observation_id, updated_at_utc)
        VALUES (1, ?, ?)
    """, (initial_cursor, utc_now()))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS gps_matcher_vehicle_state (
            collection_date TEXT NOT NULL,
            trip_id TEXT NOT NULL,
            vehicle_id TEXT NOT NULL,
            last_stop_sequence INTEGER NOT NULL DEFAULT 0,
            status_json TEXT,
            updated_at_utc TEXT NOT NULL,
            PRIMARY KEY (collection_date, trip_id, vehicle_id)
        )
    """)


def load_worker_state(conn: sqlite3.Connection, date: str, trip: str, vehicle: str):
    row = conn.execute("""
        SELECT last_stop_sequence, status_json
        FROM gps_matcher_vehicle_state
        WHERE collection_date=? AND trip_id=? AND vehicle_id=?
    """, (date, trip, vehicle)).fetchone()
    if row is None:
        return 0, {}
    try:
        statuses = json.loads(row["status_json"] or "{}")
    except (TypeError, json.JSONDecodeError):
        statuses = {}
    return int(row["last_stop_sequence"]), statuses


def save_worker_state(conn: sqlite3.Connection, date: str, trip: str,
                      vehicle: str, last_sequence: int, statuses: dict):
    conn.execute("""
        INSERT INTO gps_matcher_vehicle_state
            (collection_date, trip_id, vehicle_id, last_stop_sequence,
             status_json, updated_at_utc)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(collection_date, trip_id, vehicle_id) DO UPDATE SET
            last_stop_sequence=excluded.last_stop_sequence,
            status_json=excluded.status_json,
            updated_at_utc=excluded.updated_at_utc
    """, (date, trip, vehicle, last_sequence,
          json.dumps(statuses, default=str), utc_now()))


def ensure_operational_columns(conn: sqlite3.Connection) -> None:
    existing = {
        row["name"]
        for row in conn.execute(
            "PRAGMA table_info(operational_stop_observations)"
        ).fetchall()
    }
    if not existing:
        raise RuntimeError(
            "operational_stop_observations does not exist. Initialise the database first."
        )
    if "estimated_arrival_local" not in existing:
        conn.execute(
            "ALTER TABLE operational_stop_observations "
            "ADD COLUMN estimated_arrival_local TEXT"
        )
    if "arrival_time_method" not in existing:
        conn.execute(
            "ALTER TABLE operational_stop_observations "
            "ADD COLUMN arrival_time_method TEXT"
        )


def fetch_new_observations(conn: sqlite3.Connection, limit: int = 500):
    checkpoint = conn.execute("""
        SELECT last_observation_id FROM gps_matcher_checkpoint
        WHERE checkpoint_id=1
    """).fetchone()
    last_id = int(checkpoint[0]) if checkpoint else 0
    rows = conn.execute("""
        SELECT observation_id, collected_at_utc, vehicle_timestamp_utc,
               route_id, trip_id, vehicle_id, latitude, longitude,
               speed_mps, bearing_deg
        FROM vehicle_observations
        WHERE observation_id > ? AND route_id='T410'
        ORDER BY observation_id
        LIMIT ?
    """, (last_id, limit)).fetchall()
    return [dict(r) for r in rows]


def fetch_journey_history(conn: sqlite3.Connection, current: dict,
                          max_rows: int = MAX_HISTORY_OBSERVATIONS) -> pd.DataFrame:
    # Collection date is Malaysia-local, matching the historical grouping.
    collected = pd.Timestamp(current["collected_at_utc"])
    if collected.tzinfo is None:
        collected = collected.tz_localize("UTC")
    local_date = collected.tz_convert(LOCAL_TZ).date().isoformat()

    rows = conn.execute("""
        SELECT observation_id, collected_at_utc, vehicle_timestamp_utc,
               trip_id, vehicle_id, latitude, longitude, speed_mps, bearing_deg
        FROM vehicle_observations
        WHERE route_id='T410' AND trip_id=? AND vehicle_id=?
          AND substr(collected_at_utc, 1, 10) IN (?, ?, ?)
          AND observation_id <= ?
        ORDER BY observation_id DESC
        LIMIT ?
    """, (
        current["trip_id"], current["vehicle_id"],
        local_date,
        # UTC dates adjacent to local date cover the Malaysia midnight boundary.
        (pd.Timestamp(local_date) - pd.Timedelta(days=1)).date().isoformat(),
        (pd.Timestamp(local_date) + pd.Timedelta(days=1)).date().isoformat(),
        current["observation_id"], max_rows
    )).fetchall()
    rows = list(reversed([dict(r) for r in rows]))
    if not rows:
        return pd.DataFrame()

    records = []
    for r in rows:
        # Preserve vehicle timestamp when supplied; collection timestamp is an
        # explicit fallback because the feed may omit the vehicle timestamp.
        gps_timestamp = r["vehicle_timestamp_utc"] or r["collected_at_utc"]
        records.append({
            "gps_row_id": r["observation_id"],
            "timestamp": gps_timestamp,
            "collection_time": r["collected_at_utc"],
            "trip.tripId": r["trip_id"],
            "vehicle.id": r["vehicle_id"],
            "position.latitude": r["latitude"],
            "position.longitude": r["longitude"],
            "position.speed": r["speed_mps"],
            "position.bearing": r["bearing_deg"],
            "timestamp_source": (
                "vehicle_timestamp_utc"
                if r["vehicle_timestamp_utc"] else "collected_at_utc_fallback"
            ),
        })
    return pd.DataFrame(records)


def run_causal_dp(matcher: GPSMatcher, stops: pd.DataFrame,
                  gps_rows: pd.DataFrame):
    layers: list[list[dict]] = []
    counts: list[int] = []

    gps_rows = gps_rows.sort_values(["gps_time", "gps_row_id"]).reset_index(drop=True)
    for _, stop in stops.iterrows():
        layer = []
        for _, gps in gps_rows.iterrows():
            cand = matcher._candidate(gps, stop)
            if cand is None or pd.isna(cand["candidate_score"]):
                continue
            cand["route_backtrack_penalty"] = 0.0
            cand["candidate_score_with_progression"] = cand["candidate_score"]
            cand["stop_sequence"] = int(stop.stop_sequence)
            cand["stop_id"] = stop.stop_id
            cand["stop_name"] = stop.stop_name
            cand["shape_id"] = stop.shape_id
            cand["scheduled_arrival"] = stop.scheduled_arrival
            layer.append(cand)
        layer.sort(key=lambda x: (x["gps_time"], x["gps_row_id"]))
        layers.append(layer)
        counts.append(len(layer))

    nodes_by_layer: list[list[dict]] = []
    for layer_idx, layer in enumerate(layers):
        current_nodes = []
        for cand in layer:
            node_cost = float(cand["candidate_score"])
            best_cost = UNMATCHED_STOP_PENALTY * layer_idx + node_cost
            best_prev = None
            best_shared_run_length = 1

            for prev_layer_idx, prev_nodes in enumerate(nodes_by_layer):
                skipped = layer_idx - prev_layer_idx - 1
                for prev_node in prev_nodes:
                    prev = prev_node["candidate"]
                    same_gps_row = str(cand["gps_row_id"]) == str(prev["gps_row_id"])

                    if same_gps_row:
                        # Only allow reuse for the immediately following stop,
                        # with the same raw timestamp, and at most two stops.
                        if skipped != 0 or cand["gps_time"] != prev["gps_time"]:
                            continue
                        if prev_node["shared_run_length"] >= 2:
                            continue
                        shared_run_length = prev_node["shared_run_length"] + 1
                    else:
                        # Distinct observations must be strictly chronological.
                        if cand["gps_time"] <= prev["gps_time"]:
                            continue
                        shared_run_length = 1

                    backtrack = _backtrack_penalty(
                        cand["gps_route_measure"], prev["gps_route_measure"],
                        cand["shape_measure_range"],
                    )
                    total = (
                        prev_node["cost"]
                        + UNMATCHED_STOP_PENALTY * skipped
                        + node_cost
                        + W_PROGRESS * backtrack
                    )
                    if total < best_cost:
                        best_cost = total
                        best_prev = (prev_layer_idx, prev_node["node_idx"])
                        best_shared_run_length = shared_run_length

            current_nodes.append({
                "node_idx": len(current_nodes),
                "candidate": cand,
                "cost": best_cost,
                "predecessor": best_prev,
                "shared_run_length": best_shared_run_length,
            })
        nodes_by_layer.append(current_nodes)

    best_terminal = None
    best_total = UNMATCHED_STOP_PENALTY * len(stops)
    for layer_idx, nodes in enumerate(nodes_by_layer):
        trailing = len(stops) - layer_idx - 1
        for node in nodes:
            total = node["cost"] + UNMATCHED_STOP_PENALTY * trailing
            if total < best_total:
                best_total = total
                best_terminal = (layer_idx, node["node_idx"])

    selected = {}
    pointer = best_terminal
    while pointer is not None:
        layer_idx, node_idx = pointer
        node = nodes_by_layer[layer_idx][node_idx]
        selected[layer_idx] = node["candidate"]
        pointer = node["predecessor"]
    return selected, counts


def stop_passage_evidence(matcher: GPSMatcher, stop: pd.Series,
                          gps_rows: pd.DataFrame,
                          chosen_candidate: dict | None) -> tuple[bool, dict]:
    if gps_rows.empty:
        return False, {"reason": "no_gps_history"}

    ordered = gps_rows.sort_values(["gps_time", "gps_row_id"])
    latest = ordered.iloc[-1]
    distance_now = float(haversine_distance(
        latest.latitude, latest.longitude, stop.stop_lat, stop.stop_lon
    ))

    # Primary evidence: two latest positions have progressed beyond the stop
    # along the same GTFS shape measure used by Experiment F.
    route_measure = latest.get("gps_route_measure", np.nan)
    stop_measure = stop.get("stop_route_measure", np.nan)
    route_passed = False
    if pd.notna(route_measure) and pd.notna(stop_measure):
        later_route = ordered.tail(2)
        route_passed = (
            len(later_route) == 2
            and later_route["gps_route_measure"].notna().all()
            and (later_route["gps_route_measure"] > float(stop_measure)).all()
        )

    # Supporting evidence: after the selected candidate, distance increases
    # over successive updates, exceeds 150 m, and bearing points away.
    away_evidence = False
    away_details = {}
    if chosen_candidate is not None:
        later = ordered[ordered["gps_time"] > chosen_candidate["gps_time"]].tail(3)
        if len(later) >= MIN_AWAY_STEPS + 1:
            distances = [
                float(haversine_distance(
                    r.latitude, r.longitude, stop.stop_lat, stop.stop_lon
                ))
                for r in later.itertuples(index=False)
            ]
            increasing_steps = sum(
                distances[i] > distances[i - 1] + 5.0
                for i in range(1, len(distances))
            )
            bearing_to_stop = float(initial_bearing(
                latest.latitude, latest.longitude,
                stop.stop_lat, stop.stop_lon
            ))
            bearing_diff = (
                angular_difference(float(latest.bearing), bearing_to_stop)
                if pd.notna(latest.get("bearing", np.nan)) else np.nan
            )
            away_evidence = (
                distances[-1] >= PASS_DISTANCE_M
                and increasing_steps >= MIN_AWAY_STEPS
                and pd.notna(bearing_diff)
                and bearing_diff >= AWAY_BEARING_MIN_DEG
            )
            away_details = {
                "distance_history_m": distances,
                "bearing_to_stop_deg": bearing_to_stop,
                "bearing_away_difference_deg": bearing_diff,
                "increasing_steps": increasing_steps,
            }

    passed = bool(route_passed or away_evidence)
    return passed, {
        "route_measure_passed": bool(route_passed),
        "distance_bearing_passed": bool(away_evidence),
        "distance_now_m": distance_now,
        **away_details,
    }

def insert_operational_row(conn: sqlite3.Connection, values: dict) -> bool:
    exists = conn.execute("""
        SELECT 1 FROM operational_stop_observations
        WHERE collection_date=? AND trip_id=? AND vehicle_id=?
          AND stop_sequence=? AND experiment_version=?
        LIMIT 1
    """, (
        values["collection_date"], values["trip_id"], values["vehicle_id"],
        values["stop_sequence"], EXPERIMENT_VERSION
    )).fetchone()
    if exists:
        return False

    columns = list(values)
    placeholders = ", ".join("?" for _ in columns)
    conn.execute(
        f"INSERT INTO operational_stop_observations ({', '.join(columns)}) "
        f"VALUES ({placeholders})",
        [values[c] for c in columns],
    )
    return True



def load_latest_static_t410(conn: sqlite3.Connection) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    version_row = conn.execute("""
        SELECT v.version_id
        FROM static_feed_versions AS v
        INNER JOIN static_routes AS r
            ON r.feed_version_id = v.version_id
        WHERE r.route_id = ?
        ORDER BY v.version_id DESC
        LIMIT 1
    """, (T410_STATIC_ROUTE_ID,)).fetchone()

    if version_row is None:
        raise RuntimeError(
            f"No imported static GTFS version contains T410 route_id="
            f"{T410_STATIC_ROUTE_ID}. Run static_downloader.py first."
        )

    version_id = int(version_row["version_id"])

    schedule = pd.read_sql_query("""
        SELECT
            t.trip_id AS trip_id,
            t.route_id AS route_id,
            t.shape_id AS shape_id,
            st.stop_sequence AS stop_sequence,
            st.stop_id AS stop_id,
            st.arrival_time AS arrival_time,
            st.departure_time AS departure_time,
            s.stop_name AS stop_name,
            s.latitude AS stop_lat,
            s.longitude AS stop_lon
        FROM static_trips AS t
        INNER JOIN static_stop_times AS st
            ON st.feed_version_id = t.feed_version_id
           AND st.trip_id = t.trip_id
        INNER JOIN static_stops AS s
            ON s.feed_version_id = t.feed_version_id
           AND s.stop_id = st.stop_id
        WHERE t.feed_version_id = ?
          AND t.route_id = ?
        ORDER BY t.trip_id, st.stop_sequence
    """, conn, params=(version_id, T410_STATIC_ROUTE_ID))

    shapes = pd.read_sql_query("""
        SELECT
            shape_id,
            shape_pt_sequence,
            shape_pt_lat,
            shape_pt_lon,
            shape_dist_traveled
        FROM static_shapes
        WHERE feed_version_id = ?
          AND shape_id IN (
              SELECT DISTINCT shape_id
              FROM static_trips
              WHERE feed_version_id = ?
                AND route_id = ?
                AND shape_id IS NOT NULL
          )
        ORDER BY shape_id, shape_pt_sequence
    """, conn, params=(version_id, version_id, T410_STATIC_ROUTE_ID))

    if schedule.empty:
        raise RuntimeError(
            f"Static GTFS version {version_id} has no T410 stop-time records."
        )
    if shapes.empty:
        raise RuntimeError(
            f"Static GTFS version {version_id} has no T410 shape records."
        )

    return schedule, shapes, version_id


def resolve_arrival_timestamps(
    conn: sqlite3.Connection,
    local_date: str,
    trip_id: str,
    vehicle_id: str,
    stop: pd.Series,
    gps_row_id: int,
    gps_time: pd.Timestamp,
) -> tuple[pd.Timestamp, pd.Timestamp | None, str, dict]:
    previous = conn.execute("""
        SELECT stop_sequence, gps_row_id, gps_time_local,
               actual_arrival_local, estimated_arrival_local,
               scheduled_arrival_local
        FROM operational_stop_observations
        WHERE collection_date=? AND trip_id=? AND vehicle_id=?
          AND experiment_version=? AND stop_sequence=?
        LIMIT 1
    """, (
        local_date, trip_id, vehicle_id, EXPERIMENT_VERSION,
        int(stop["stop_sequence"]) - 1,
    )).fetchone()

    if previous is not None and previous["gps_row_id"] is not None:
        if str(previous["gps_row_id"]) == str(gps_row_id):
            previous_value = (
                previous["estimated_arrival_local"]
                or previous["actual_arrival_local"]
                or previous["gps_time_local"]
            )
            if previous_value:
                previous_estimate = pd.Timestamp(previous_value)
                previous_scheduled = pd.Timestamp(previous["scheduled_arrival_local"])
                current_scheduled = pd.Timestamp(stop["scheduled_arrival"])
                offset = current_scheduled - previous_scheduled
                if offset.total_seconds() > 0:
                    estimated = previous_estimate + offset
                    return estimated, None, "schedule_offset_from_shared_gps", {
                        "shared_gps_row_id": int(gps_row_id),
                        "scheduled_offset_seconds": float(offset.total_seconds()),
                        "previous_stop_sequence": int(previous["stop_sequence"]),
                        "previous_estimated_arrival_local": previous_estimate.isoformat(),
                    }

    return gps_time, gps_time, "gps_observed", {
        "shared_gps_row_id": None,
        "scheduled_offset_seconds": 0.0,
    }


def process_observation(conn: sqlite3.Connection, observation: dict,
                        schedule_all: pd.DataFrame, shapes_all: pd.DataFrame):
    trip_id = str(observation.get("trip_id") or "").strip()
    vehicle_id = str(observation.get("vehicle_id") or "").strip()
    if not trip_id or not vehicle_id:
        return

    collected = pd.Timestamp(observation["collected_at_utc"])
    if collected.tzinfo is None:
        collected = collected.tz_localize("UTC")
    local_date = collected.tz_convert(LOCAL_TZ).date().isoformat()

    trip_schedule = schedule_all[
        schedule_all["trip_id"].astype(str).eq(trip_id)
    ].copy()
    if trip_schedule.empty:
        logger.warning("No static T410 schedule for realtime trip_id=%s", trip_id)
        return

    trip_shapes = shapes_all[
        shapes_all["shape_id"].astype(str).isin(
            trip_schedule["shape_id"].astype(str).unique()
        )
    ].copy()
    if trip_shapes.empty:
        logger.warning("No shape geometry for trip_id=%s", trip_id)
        return

    last_sequence, _ = load_worker_state(
        conn, local_date, trip_id, vehicle_id
    )

    history = fetch_journey_history(conn, observation)
    if history.empty:
        return

    matcher = GPSMatcher(history, trip_schedule, trip_shapes)
    rt = matcher.realtime.sort_values(["gps_time", "gps_row_id"]).reset_index(drop=True)

    # Use the normalised, geometry-enriched schedule prepared by Experiment F.
    upcoming = matcher.schedule[
        matcher.schedule["stop_sequence"] > last_sequence
    ].sort_values("stop_sequence").head(LOOKAHEAD_STOPS).copy()

    if upcoming.empty:
        return

    upcoming["scheduled_arrival"] = [
        pd.Timestamp(local_date) + pd.to_timedelta(gtfs_time_seconds(v), unit="s")
        for v in upcoming["arrival_time"]
    ]

    # A single causal DP run evaluates several upcoming stops simultaneously.
    selected, candidate_counts = run_causal_dp(matcher, upcoming, rt)

    statuses = {}
    latest = rt.iloc[-1]
    latest_distances = {}
    for idx, stop in upcoming.reset_index(drop=True).iterrows():
        distance = float(haversine_distance(
            latest.latitude, latest.longitude, stop.stop_lat, stop.stop_lon
        ))
        latest_distances[str(int(stop.stop_sequence))] = distance
        chosen = selected.get(idx)
        if chosen is None:
            status = "upcoming"
        elif distance <= PASS_DISTANCE_M:
            status = "near_stop"
        else:
            status = "candidate_pending_passage"
        statuses[str(int(stop.stop_sequence))] = {
            "stop_id": str(stop.stop_id),
            "stop_name": str(stop.stop_name),
            "status": status,
            "distance_m": distance,
            "candidate_count": int(candidate_counts[idx]),
            "candidate_score": (
                float(chosen["candidate_score"]) if chosen else None
            ),
        }

    # Commit only sequential stops with causal evidence that the bus has passed.
    committed = last_sequence
    for idx, stop in upcoming.reset_index(drop=True).iterrows():
        chosen = selected.get(idx)
        passed, evidence = stop_passage_evidence(
            matcher, stop, rt, chosen
        )
        # Do not finalise a later stop while an earlier scheduled stop remains
        # unresolved; the route sequence is preserved.
        if not passed:
            break

        status = (
            "matched" if chosen is not None
            else "no_candidate" if candidate_counts[idx] == 0
            else "unmatched_sequence_constraint"
        )

        if chosen is not None:
            gps_id = int(chosen["gps_row_id"])
            source = conn.execute("""
                SELECT observation_id FROM vehicle_observations
                WHERE observation_id=?
            """, (gps_id,)).fetchone()
        else:
            gps_id = None
            source = None

        if chosen is not None and source:
                scheduled = stop["scheduled_arrival"]
                gps_time = pd.Timestamp(chosen["gps_time"])
                estimated_arrival, independently_observed_arrival, arrival_method, arrival_details = (
                    resolve_arrival_timestamps(
                        conn, local_date, trip_id, vehicle_id, stop,
                        gps_id, gps_time,
                    )
                )
                delay_min = (estimated_arrival - scheduled).total_seconds() / 60.0
                values = {
                    "source_observation_id": gps_id,
                    "collection_date": local_date,
                    "trip_id": trip_id,
                    "vehicle_id": vehicle_id,
                    "stop_sequence": int(stop.stop_sequence),
                    "stop_id": str(stop.stop_id),
                    "stop_name": str(stop.stop_name),
                    "shape_id": str(stop.shape_id),
                    "scheduled_arrival_local": scheduled.isoformat(),
                    "collection_time_local": (
                        chosen["collection_time"].isoformat()
                        if pd.notna(chosen["collection_time"]) else None
                    ),
                    "gps_time_local": gps_time.isoformat(),
                    "actual_arrival_local": (
                        independently_observed_arrival.isoformat()
                        if independently_observed_arrival is not None else None
                    ),
                    "estimated_arrival_local": estimated_arrival.isoformat(),
                    "arrival_time_method": arrival_method,
                    "delay_min": float(delay_min),
                    "latitude": float(chosen["latitude"]),
                    "longitude": float(chosen["longitude"]),
                    "speed_mps": (
                        float(chosen["speed"]) if pd.notna(chosen["speed"]) else None
                    ),
                    "vehicle_bearing": (
                        float(chosen["vehicle_bearing"])
                        if pd.notna(chosen["vehicle_bearing"]) else None
                    ),
                    "distance_m": float(chosen["distance_m"]),
                    "cross_track_distance_m": (
                        float(chosen["cross_track_distance_m"])
                        if pd.notna(chosen["cross_track_distance_m"]) else None
                    ),
                    "route_bearing": (
                        float(chosen["route_bearing"])
                        if pd.notna(chosen["route_bearing"]) else None
                    ),
                    "bearing_difference_deg": (
                        float(chosen["bearing_difference_deg"])
                        if pd.notna(chosen["bearing_difference_deg"]) else None
                    ),
                    "gps_route_measure": (
                        float(chosen["gps_route_measure"])
                        if pd.notna(chosen["gps_route_measure"]) else None
                    ),
                    "stop_route_measure": (
                        float(chosen["stop_route_measure"])
                        if pd.notna(chosen["stop_route_measure"]) else None
                    ),
                    "along_route_difference": (
                        float(chosen["along_route_difference"])
                        if pd.notna(chosen["along_route_difference"]) else None
                    ),
                    "stop_measure_source": stop.get("stop_measure_source"),
                    "candidate_count": int(candidate_counts[idx]),
                    "candidate_score": float(chosen["candidate_score"]),
                    "geometry_review_flag": (
                        "geometry_unavailable"
                        if pd.isna(chosen["cross_track_distance_m"])
                        else "large_cross_track"
                        if chosen["cross_track_distance_m"] > 150
                        else "large_bearing_difference"
                        if pd.notna(chosen["bearing_difference_deg"])
                        and chosen["bearing_difference_deg"] > 90
                        else "no_geometry_warning"
                    ),
                    "match_status": "matched",
                    "gps_row_id": str(gps_id),
                    "experiment_version": EXPERIMENT_VERSION,
                    "diagnostics_json": json.dumps({
                        "passage_evidence": evidence,
                        "arrival_time_method": arrival_method,
                        "arrival_estimation": arrival_details,
                        "timestamp_source": (
                            "vehicle_timestamp_utc"
                            if observation.get("vehicle_timestamp_utc")
                            else "collected_at_utc_fallback"
                        ),
                        "candidate_score_components": {
                            "distance_m": chosen["distance_m"],
                            "cross_track_distance_m": chosen["cross_track_distance_m"],
                            "bearing_difference_deg": chosen["bearing_difference_deg"],
                            "along_route_difference": chosen["along_route_difference"],
                        },
                    }, default=str),
                }
                insert_operational_row(conn, values)
        else:
            values = {
                "source_observation_id": None,
                "collection_date": local_date,
                "trip_id": trip_id,
                "vehicle_id": vehicle_id,
                "stop_sequence": int(stop.stop_sequence),
                "stop_id": str(stop.stop_id),
                "stop_name": str(stop.stop_name),
                "shape_id": str(stop.shape_id),
                "scheduled_arrival_local": stop["scheduled_arrival"].isoformat(),
                "collection_time_local": None,
                "gps_time_local": None,
                "actual_arrival_local": None,
                "estimated_arrival_local": None,
                "arrival_time_method": "unmatched",
                "delay_min": None,
                "latitude": None,
                "longitude": None,
                "speed_mps": None,
                "vehicle_bearing": None,
                "distance_m": None,
                "cross_track_distance_m": None,
                "route_bearing": None,
                "bearing_difference_deg": None,
                "gps_route_measure": None,
                "stop_route_measure": (
                    float(stop["stop_route_measure"])
                    if pd.notna(stop["stop_route_measure"]) else None
                ),
                "along_route_difference": None,
                "stop_measure_source": stop.get("stop_measure_source"),
                "candidate_count": int(candidate_counts[idx]),
                "candidate_score": None,
                "geometry_review_flag": None,
                "match_status": status,
                "gps_row_id": None,
                "experiment_version": EXPERIMENT_VERSION,
                "diagnostics_json": json.dumps({
                    "passage_evidence": evidence,
                    "reason": "stop_passed_without_selectable_gps_candidate",
                }, default=str),
            }
            insert_operational_row(conn, values)

        committed = int(stop.stop_sequence)
        statuses[str(committed)] = {
            "stop_id": str(stop.stop_id),
            "stop_name": str(stop.stop_name),
            "status": status,
            "passage_evidence": evidence,
        }

    save_worker_state(
        conn, local_date, trip_id, vehicle_id, committed, statuses
    )


def main():
    parser = argparse.ArgumentParser(
        description="Causal live T410 GPS matcher using Experiment-F scoring"
    )
    parser.add_argument(
        "--poll-seconds", type=float, default=POLL_SECONDS,
        help="Polling interval in seconds (default: 2)"
    )
    parser.add_argument("--once", action="store_true", help="Process available new rows once and exit")
    parser.add_argument(
        "--replay-existing", action="store_true",
        help="Start from observation ID 0 on first run (normally live mode starts with new observations only)",
    )
    args = parser.parse_args()

    db_path = DB_PATH
    if not db_path.exists():
        raise FileNotFoundError(
            f"Database not found: {db_path}. "
            "Expected data/transit_reliant.db beside gps_matcher_live.py."
        )

    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA journal_mode=WAL")

    schedule, shapes, static_version_id = load_latest_static_t410(conn)
    ensure_worker_tables(conn, replay_existing=args.replay_existing)
    ensure_operational_columns(conn)
    conn.commit()

    logger.info("Live matcher started")
    logger.info("Database: %s", db_path.resolve())
    logger.info(
        "Loaded static T410 version_id=%d | Schedule rows: %d | Shape rows: %d",
        static_version_id, len(schedule), len(shapes)
    )
    logger.info("Experiment version: %s", EXPERIMENT_VERSION)

    try:
        while True:
            rows = fetch_new_observations(conn)
            if not rows:
                if args.once:
                    break
                time.sleep(max(0.5, args.poll_seconds))
                continue

            for observation in rows:
                # In WAL mode, a transaction that first reads and later tries to
                # write can fail with SQLITE_BUSY_SNAPSHOT if the collector commits
                # a write in between. Roll back and retry the *whole observation*
                # in a fresh transaction; never advance the checkpoint on failure.
                max_attempts = 6
                for attempt in range(1, max_attempts + 1):
                    try:
                        conn.execute("BEGIN")
                        process_observation(conn, observation, schedule, shapes)
                        conn.execute("""
                            UPDATE gps_matcher_checkpoint
                            SET last_observation_id=?, updated_at_utc=?
                            WHERE checkpoint_id=1
                        """, (int(observation["observation_id"]), utc_now()))
                        conn.commit()
                        break
                    except sqlite3.OperationalError as exc:
                        conn.rollback()
                        is_lock_error = "locked" in str(exc).lower() or "busy" in str(exc).lower()
                        if is_lock_error and attempt < max_attempts:
                            delay = min(8.0, 0.5 * (2 ** (attempt - 1)))
                            logger.warning(
                                "SQLite busy while processing observation_id=%s "
                                "(attempt %d/%d); retrying in %.1fs",
                                observation["observation_id"], attempt, max_attempts, delay,
                            )
                            time.sleep(delay)
                            continue
                        logger.exception(
                            "Failed processing observation_id=%s after %d attempt(s)",
                            observation["observation_id"], attempt,
                        )
                        raise
                    except Exception:
                        conn.rollback()
                        logger.exception(
                            "Failed processing observation_id=%s",
                            observation["observation_id"],
                        )
                        # Stop rather than silently skip a bad observation.
                        raise
                else:
                    # Defensive guard; the loop should either commit or raise.
                    raise RuntimeError(
                        f"Could not process observation_id={observation['observation_id']}"
                    )

            if args.once:
                break

    finally:
        conn.close()
        logger.info("Live matcher stopped")


if __name__ == "__main__":
    main()
