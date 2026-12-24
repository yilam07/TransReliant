from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import argparse
import math
import sys

# Make project-root config importable when this script is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import PROCESSED_DIR

import numpy as np
import pandas as pd

# Experiment-F configuration settings.
TIME_WINDOW_BEFORE_MIN = 5
TIME_WINDOW_AFTER_MIN = 10
MAX_STOP_DISTANCE_M = 300
MAX_CROSS_TRACK_M = 150
MIN_SPEED_FOR_BEARING = 1.0
EARTH_RADIUS_M = 6_371_000
W_STOP = 0.50
W_CROSS = 0.20
W_BEARING = 0.15
W_ALONG = 0.15
W_PROGRESS = 0.15
UNMATCHED_STOP_PENALTY = 1.0

JOURNEY_COLS = ["collection_date", "trip_id", "vehicle_id"]


def _first_existing(df: pd.DataFrame, names: list[str]) -> Optional[str]:
    return next((name for name in names if name in df.columns), None)


def _normalise_realtime_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    aliases = {
        "trip_id": ["trip.tripId", "tripId"],
        "vehicle_id": ["vehicle.id", "vehicleId"],
        "gps_time": ["timestamp", "vehicle.timestamp", "gps_timestamp", "vehicle_timestamp_utc"],
        "collection_time": ["record_timestamp", "collected_at", "collected_at_utc"],
        "latitude": ["vehicle.position.latitude", "position.latitude"],
        "longitude": ["vehicle.position.longitude", "position.longitude"],
        "speed": ["vehicle.position.speed", "position.speed", "speed_mps"],
        "bearing": ["vehicle.position.bearing", "position.bearing", "bearing_deg"],
    }
    for standard, options in aliases.items():
        if standard not in df.columns:
            found = _first_existing(df, options)
            if found:
                df = df.rename(columns={found: standard})
    required = ["trip_id", "vehicle_id", "gps_time", "latitude", "longitude"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Realtime CSV is missing required columns: {missing}")
    if "collection_time" not in df.columns:
        # Collection time is retained as diagnostic metadata only. If absent,
        # use GPS time for grouping and clearly label the diagnostic field.
        df["collection_time"] = df["gps_time"]
    for col in ["latitude", "longitude", "speed", "bearing"]:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["trip_id"] = df["trip_id"].astype("string").str.strip()
    df["vehicle_id"] = df["vehicle_id"].astype("string").str.strip()
    # Current collector timestamps are UTC-aware; older data exports may
    # contain timezone-naive Malaysia-local timestamps. Preserve that distinction.
    def _collection_to_local(value):
        if pd.isna(value):
            return pd.NaT
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is not None:
            return stamp.tz_convert("Asia/Kuala_Lumpur").tz_localize(None)
        return stamp
    df["collection_time"] = df["collection_time"].map(_collection_to_local)

    raw_gps = df["gps_time"]
    numeric = pd.to_numeric(raw_gps, errors="coerce")
    if numeric.notna().mean() >= 0.95:
        gps = pd.to_datetime(numeric, unit="s", utc=True, errors="coerce")
    else:
        gps = pd.to_datetime(raw_gps, utc=True, errors="coerce")
    df["gps_time"] = gps.dt.tz_convert("Asia/Kuala_Lumpur").dt.tz_localize(None)
    df = df.dropna(subset=["trip_id", "vehicle_id", "gps_time", "latitude", "longitude"]).copy()
    if "gps_row_id" not in df.columns:
        df["gps_row_id"] = np.arange(len(df), dtype=np.int64)
    df["collection_date"] = df["collection_time"].dt.date
    missing_date = df["collection_date"].isna()
    df.loc[missing_date, "collection_date"] = df.loc[missing_date, "gps_time"].dt.date
    return df


def _normalise_schedule(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    required = ["trip_id", "stop_sequence", "stop_id", "arrival_time", "stop_lat", "stop_lon", "shape_id"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Static schedule CSV is missing required columns: {missing}")
    if "stop_name" not in df:
        df["stop_name"] = df["stop_id"].astype(str)
    for col in ["stop_sequence", "stop_lat", "stop_lon", "shape_dist_traveled"]:
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["trip_id", "shape_id", "stop_id"]:
        df[col] = df[col].astype("string").str.strip()
    df = df.dropna(subset=["trip_id", "stop_sequence", "arrival_time", "stop_lat", "stop_lon", "shape_id"]).copy()
    df["stop_sequence"] = df["stop_sequence"].astype(int)
    # Prevent silently mixing conflicting
    # static GTFS versions for the same trip/stop sequence.
    check_cols = [c for c in ["stop_id", "arrival_time", "shape_id",
                              "shape_dist_traveled", "stop_lat", "stop_lon"]
                  if c in df.columns]
    conflicts = df.groupby(["trip_id", "stop_sequence"])[check_cols].nunique(dropna=False)
    bad = conflicts[(conflicts > 1).any(axis=1)]
    if not bad.empty:
        raise ValueError(
            "Conflicting GTFS schedule versions found for trip_id + stop_sequence. "
            "Select one consistent static GTFS version before replay.\n"
            f"{bad.head(20)}"
        )
    df = df.drop_duplicates(subset=["trip_id", "stop_sequence"], keep="first")
    return df


def gtfs_time_seconds(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    try:
        h, m, s = map(int, str(value).strip().split(":"))
        return h * 3600 + m * 60 + s
    except (ValueError, TypeError):
        return np.nan


def haversine_distance(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def initial_bearing(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def angular_difference(a, b):
    return abs((float(a) - float(b) + 180) % 360 - 180)


def local_xy(lat, lon, ref_lat, ref_lon):
    x = np.radians(lon - ref_lon) * EARTH_RADIUS_M * np.cos(np.radians(ref_lat))
    y = np.radians(lat - ref_lat) * EARTH_RADIUS_M
    return x, y


def project_to_segment(lat, lon, a_lat, a_lon, b_lat, b_lon):
    ax, ay = local_xy(a_lat, a_lon, lat, lon)
    bx, by = local_xy(b_lat, b_lon, lat, lon)
    vx, vy = bx - ax, by - ay
    denom = vx * vx + vy * vy
    t = 0.0 if denom == 0 else np.clip(-(ax * vx + ay * vy) / denom, 0, 1)
    qx, qy = ax + t * vx, ay + t * vy
    return float(np.hypot(qx, qy)), float(t), float(initial_bearing(a_lat, a_lon, b_lat, b_lon))


def prepare_shapes(shapes: pd.DataFrame) -> pd.DataFrame:
    required = {"shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"}
    missing = required - set(shapes.columns)
    if missing:
        raise ValueError(f"Shapes CSV is missing columns: {sorted(missing)}")
    s = shapes.copy()
    for col in ["shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"]:
        s[col] = pd.to_numeric(s[col], errors="coerce")
    if "shape_dist_traveled" not in s:
        s["shape_dist_traveled"] = np.nan
    s["shape_dist_traveled"] = pd.to_numeric(s["shape_dist_traveled"], errors="coerce")
    s = s.dropna(subset=["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"])
    s["shape_id"] = s["shape_id"].astype("string").str.strip()
    s = s.sort_values(["shape_id", "shape_pt_sequence"]).drop_duplicates(["shape_id", "shape_pt_sequence"]).reset_index(drop=True)
    s["shape_dist_traveled_derived_m"] = np.nan
    for sid, idx in s.groupby("shape_id").groups.items():
        g = s.loc[idx].sort_values("shape_pt_sequence")
        cumulative = [0.0]
        for j in range(1, len(g)):
            prev, cur = g.iloc[j - 1], g.iloc[j]
            cumulative.append(float(haversine_distance(prev.shape_pt_lat, prev.shape_pt_lon, cur.shape_pt_lat, cur.shape_pt_lon)))
        s.loc[g.index, "shape_dist_traveled_derived_m"] = cumulative
    s["shape_measure"] = np.nan
    for sid, idx in s.groupby("shape_id").groups.items():
        g = s.loc[idx]
        s.loc[idx, "shape_measure"] = g["shape_dist_traveled"] if g["shape_dist_traveled"].notna().all() else g["shape_dist_traveled_derived_m"]
    return s


def project_point_to_shape(lat, lon, shape_points):
    g = shape_points.sort_values("shape_pt_sequence").reset_index(drop=True)
    best = None
    for i in range(len(g) - 1):
        a, b = g.iloc[i], g.iloc[i + 1]
        cross, frac, route_bearing = project_to_segment(lat, lon, a.shape_pt_lat, a.shape_pt_lon, b.shape_pt_lat, b.shape_pt_lon)
        ma, mb = a.shape_measure, b.shape_measure
        measure = np.nan if pd.isna(ma) or pd.isna(mb) else float(ma + frac * (mb - ma))
        candidate = (cross, route_bearing, measure)
        if best is None or cross < best[0]:
            best = candidate
    return best if best is not None else (np.nan, np.nan, np.nan)


def _score_normalised(value, scale):
    if pd.isna(value):
        return np.nan
    return float(np.clip(float(value) / scale, 0, 1))


def _weighted_score(parts):
    available = [(w, v) for w, v in parts if pd.notna(v)]
    if not available:
        return np.nan
    return float(sum(w * v for w, v in available) / sum(w for w, _ in available))


def _backtrack_penalty(current_measure, previous_measure, measure_range):
    if any(pd.isna(x) for x in [current_measure, previous_measure, measure_range]) or measure_range <= 0:
        return 0.0
    backward = max(float(previous_measure) - float(current_measure), 0.0)
    return float(np.clip(backward / float(measure_range), 0, 1))


@dataclass
class VehicleMatchingState:
    vehicle_id: str
    trip_id: str
    next_stop_index: int = 0
    last_gps_timestamp: Optional[pd.Timestamp] = None
    last_gps_row_id: Any = None
    last_route_measure: float = np.nan
    matched_stop_sequences: set = field(default_factory=set)


class GPSMatcher:
    def __init__(self, realtime: pd.DataFrame, schedule: pd.DataFrame, shapes: pd.DataFrame):
        self.realtime = _normalise_realtime_columns(realtime)
        self.schedule = _normalise_schedule(schedule)
        self.shapes = prepare_shapes(shapes)
        self.shapes_by_id = {sid: g.sort_values("shape_pt_sequence").reset_index(drop=True) for sid, g in self.shapes.groupby("shape_id")}
        self._prepare_schedule_geometry()
        self._prepare_gps_geometry()

    def _prepare_schedule_geometry(self):
        records = []
        for row in self.schedule.itertuples(index=False):
            sid = str(row.shape_id)
            shp = self.shapes_by_id.get(sid)
            if shp is None or len(shp) < 2:
                cross, _, projected = np.nan, np.nan, np.nan
                shape_has_supplied = False
            else:
                cross, _, projected = project_point_to_shape(row.stop_lat, row.stop_lon, shp)
                shape_has_supplied = shp["shape_dist_traveled"].notna().all()
            supplied = getattr(row, "shape_dist_traveled", np.nan)
            measure = float(supplied) if pd.notna(supplied) and shape_has_supplied else projected
            records.append({"trip_id": row.trip_id, "stop_sequence": row.stop_sequence, "stop_route_measure": measure, "stop_measure_source": "stop_times_shape_dist_traveled" if pd.notna(supplied) and shape_has_supplied else "projected_from_stop_coordinate", "stop_projection_cross_track_m": cross})
        self.schedule = self.schedule.merge(pd.DataFrame(records), on=["trip_id", "stop_sequence"], how="left", validate="one_to_one")
        ranges = self.shapes.groupby("shape_id")["shape_measure"].agg(shape_measure_min="min", shape_measure_max="max").reset_index()
        ranges["shape_measure_range"] = ranges.shape_measure_max - ranges.shape_measure_min
        self.shape_ranges = ranges.set_index("shape_id")["shape_measure_range"].to_dict()

    def _prepare_gps_geometry(self):
        geometry = []
        for trip_id, group in self.realtime.groupby("trip_id", sort=False):
            shape_ids = self.schedule.loc[self.schedule.trip_id.eq(trip_id), "shape_id"].dropna().astype(str).unique()
            if len(shape_ids) != 1:
                continue
            sid = shape_ids[0]
            shp = self.shapes_by_id.get(sid)
            if shp is None or len(shp) < 2:
                continue
            for row in group.itertuples(index=False):
                cross, route_bearing, measure = project_point_to_shape(row.latitude, row.longitude, shp)
                bearing_diff = np.nan
                if pd.notna(row.bearing) and pd.notna(row.speed) and row.speed >= MIN_SPEED_FOR_BEARING and pd.notna(route_bearing):
                    bearing_diff = angular_difference(row.bearing, route_bearing)
                geometry.append({"gps_row_id": row.gps_row_id, "shape_id": sid, "cross_track_distance_m": cross, "route_bearing": route_bearing, "bearing_difference_deg": bearing_diff, "gps_route_measure": measure})
        if geometry:
            self.realtime = self.realtime.merge(pd.DataFrame(geometry), on="gps_row_id", how="left", validate="one_to_one")
        else:
            for col in ["shape_id", "cross_track_distance_m", "route_bearing", "bearing_difference_deg", "gps_route_measure"]:
                self.realtime[col] = np.nan

    def _candidate(self, gps: pd.Series, stop: pd.Series) -> Optional[dict]:
        scheduled = stop["scheduled_arrival"]
        start = scheduled - pd.Timedelta(minutes=TIME_WINDOW_BEFORE_MIN)
        end = scheduled + pd.Timedelta(minutes=TIME_WINDOW_AFTER_MIN)
        if not (start <= gps.gps_time <= end):
            return None
        distance = float(haversine_distance(gps.latitude, gps.longitude, stop.stop_lat, stop.stop_lon))
        if distance > MAX_STOP_DISTANCE_M:
            return None
        route_range = self.shape_ranges.get(str(stop.shape_id), np.nan)
        along_diff = abs(float(gps.gps_route_measure) - float(stop.stop_route_measure)) if pd.notna(gps.gps_route_measure) and pd.notna(stop.stop_route_measure) else np.nan
        along_score = min(along_diff / route_range, 1.0) if pd.notna(along_diff) and pd.notna(route_range) and route_range > 0 else np.nan
        score = _weighted_score([
            (W_STOP, _score_normalised(distance, MAX_STOP_DISTANCE_M)),
            (W_CROSS, _score_normalised(gps.cross_track_distance_m, MAX_CROSS_TRACK_M)),
            (W_BEARING, _score_normalised(gps.bearing_difference_deg, 180)),
            (W_ALONG, along_score),
        ])
        return {
            "gps_row_id": gps.gps_row_id, "gps_time": gps.gps_time,
            "collection_time": gps.collection_time, "latitude": gps.latitude,
            "longitude": gps.longitude, "speed": gps.speed,
            "vehicle_bearing": gps.bearing, "distance_m": distance,
            "cross_track_distance_m": gps.cross_track_distance_m,
            "route_bearing": gps.route_bearing,
            "bearing_difference_deg": gps.bearing_difference_deg,
            "gps_route_measure": gps.gps_route_measure,
            "stop_route_measure": stop.stop_route_measure,
            "along_route_difference": along_diff,
            "shape_measure_range": route_range,
            "candidate_score": score,
        }

    def replay(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        output: list[dict] = []
        diagnostics: list[dict] = []
        schedule_lookup = {
            str(key): group.sort_values("stop_sequence").copy().reset_index(drop=True)
            for key, group in self.schedule.groupby("trip_id", sort=False)
        }

        for journey_key, rt in self.realtime.groupby(JOURNEY_COLS, sort=False, dropna=False):
            day, trip_id, vehicle_id = journey_key
            stops = schedule_lookup.get(str(trip_id))
            if stops is None or stops.empty:
                continue
            rt = rt.sort_values(["gps_time", "gps_row_id"]).copy().reset_index(drop=True)
            stops = stops.copy().reset_index(drop=True)
            stops["scheduled_arrival"] = [
                pd.Timestamp(str(day)) + pd.to_timedelta(gtfs_time_seconds(v), unit="s")
                for v in stops["arrival_time"]
            ]

            # Build a candidate layer for every scheduled stop. A GPS point may
            # appear in several layers, but the DP can select it at most once.
            layers: list[list[dict]] = []
            candidate_counts: list[int] = []
            for _, stop in stops.iterrows():
                layer = []
                for gps in rt.itertuples(index=False):
                    candidate = self._candidate(pd.Series(gps._asdict()), stop)
                    if candidate is None or pd.isna(candidate["candidate_score"]):
                        continue
                    candidate["route_backtrack_penalty"] = 0.0
                    candidate["candidate_score_with_progression"] = candidate["candidate_score"]
                    candidate["stop_sequence"] = int(stop.stop_sequence)
                    candidate["stop_id"] = stop.stop_id
                    candidate["stop_name"] = stop.stop_name
                    candidate["shape_id"] = stop.shape_id
                    candidate["scheduled_arrival"] = stop.scheduled_arrival
                    layer.append(candidate)
                layer.sort(key=lambda x: (x["gps_time"], x["gps_row_id"]))
                layers.append(layer)
                candidate_counts.append(len(layer))

            # Dynamic programming over stop layers. Each node stores its
            # minimum cumulative cost and predecessor node.
            nodes_by_layer: list[list[dict]] = []
            for layer_idx, layer in enumerate(layers):
                current_nodes = []
                for cand in layer:
                    node_cost = float(cand["candidate_score"])
                    best_cost = UNMATCHED_STOP_PENALTY * layer_idx + node_cost
                    best_prev = None
                    for prev_layer_idx, prev_nodes in enumerate(nodes_by_layer):
                        skipped = layer_idx - prev_layer_idx - 1
                        for prev_node in prev_nodes:
                            prev = prev_node["candidate"]
                            if cand["gps_time"] <= prev["gps_time"]:
                                continue
                            if cand["gps_row_id"] == prev["gps_row_id"]:
                                continue
                            backtrack = _backtrack_penalty(
                                cand["gps_route_measure"], prev["gps_route_measure"],
                                cand["shape_measure_range"]
                            )
                            transition = W_PROGRESS * backtrack
                            total = (prev_node["cost"] +
                                     UNMATCHED_STOP_PENALTY * skipped +
                                     node_cost + transition)
                            if total < best_cost:
                                best_cost = total
                                best_prev = (prev_layer_idx, prev_node["node_idx"])
                    current_nodes.append({
                        "node_idx": len(current_nodes), "candidate": cand,
                        "cost": best_cost, "predecessor": best_prev,
                    })
                nodes_by_layer.append(current_nodes)

            # Select the globally cheapest path, accounting for trailing
            # unmatched stops, then backtrack to recover selected candidates.
            best_terminal = None
            best_total_cost = UNMATCHED_STOP_PENALTY * len(stops)
            for layer_idx, nodes in enumerate(nodes_by_layer):
                trailing = len(stops) - layer_idx - 1
                for node in nodes:
                    total = node["cost"] + UNMATCHED_STOP_PENALTY * trailing
                    if total < best_total_cost:
                        best_total_cost = total
                        best_terminal = (layer_idx, node["node_idx"])

            selected_by_layer: dict[int, dict] = {}
            pointer = best_terminal
            while pointer is not None:
                layer_idx, node_idx = pointer
                node = nodes_by_layer[layer_idx][node_idx]
                selected_by_layer[layer_idx] = node["candidate"]
                pointer = node["predecessor"]

            for idx, stop in stops.iterrows():
                base = {
                    "collection_date": day, "trip_id": trip_id,
                    "vehicle_id": vehicle_id,
                    "stop_sequence": int(stop.stop_sequence),
                    "stop_id": stop.stop_id, "stop_name": stop.stop_name,
                    "shape_id": stop.shape_id,
                    "scheduled_arrival": stop.scheduled_arrival,
                    "candidate_count": candidate_counts[idx],
                }
                chosen = selected_by_layer.get(idx)
                if chosen is None:
                    base["match_status"] = "no_candidate" if candidate_counts[idx] == 0 else "unmatched_sequence_constraint"
                else:
                    backtrack = 0.0
                    # Recompute transition penalty against the previous selected
                    # stop for transparent diagnostics; it never changes selection.
                    prior = selected_by_layer.get(idx - 1)
                    if prior is not None:
                        backtrack = _backtrack_penalty(
                            chosen["gps_route_measure"], prior["gps_route_measure"],
                            chosen["shape_measure_range"]
                        )
                    geometry_flag = (
                        "geometry_unavailable" if pd.isna(chosen["cross_track_distance_m"])
                        else "large_cross_track" if chosen["cross_track_distance_m"] > MAX_CROSS_TRACK_M
                        else "large_bearing_difference" if pd.notna(chosen["bearing_difference_deg"]) and chosen["bearing_difference_deg"] > 90
                        else "no_geometry_warning"
                    )
                    delay = (chosen["gps_time"] - stop.scheduled_arrival).total_seconds() / 60
                    base.update(chosen)
                    base.update({
                        "actual_arrival": chosen["gps_time"], "delay_min": delay,
                        "candidate_score_with_progression": chosen["candidate_score"] + W_PROGRESS * backtrack,
                        "route_backtrack_penalty": backtrack,
                        "geometry_review_flag": geometry_flag,
                        "match_status": "matched",
                    })
                output.append(base)

            matched_count = len(selected_by_layer)
            diagnostics.append({
                "collection_date": day, "trip_id": trip_id,
                "vehicle_id": vehicle_id, "gps_observations": len(rt),
                "scheduled_stops": len(stops), "matched_stops": matched_count,
                "matching_rate_pct": round(100 * matched_count / len(stops), 2) if len(stops) else np.nan,
                "candidate_stop_instances": int(sum(candidate_counts)),
            })

        result = pd.DataFrame(output)
        if not result.empty:
            result = result.sort_values(JOURNEY_COLS + ["stop_sequence"]).reset_index(drop=True)
        return result, pd.DataFrame(diagnostics)


def run_replay(realtime_path: str | Path, schedule_path: str | Path, shapes_path: str | Path,
               output_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    realtime = pd.read_csv(realtime_path, low_memory=False)
    schedule = pd.read_csv(schedule_path, low_memory=False)
    shapes = pd.read_csv(shapes_path, low_memory=False)
    matcher = GPSMatcher(realtime, schedule, shapes)
    matches, diagnostics = matcher.replay()
    out = Path(output_dir) if output_dir is not None else PROCESSED_DIR
    out.mkdir(parents=True, exist_ok=True)
    matches.to_csv(out / "t410_online_replay_matches.csv", index=False)
    diagnostics.to_csv(out / "t410_online_replay_diagnostics.csv", index=False)
    summary = matches.groupby("match_status").size().rename("rows").reset_index() if not matches.empty else pd.DataFrame()
    summary.to_csv(out / "t410_online_replay_status_summary.csv", index=False)
    return matches, diagnostics


def main():
    parser = argparse.ArgumentParser(description="Chronological T410 GPS matching replay")
    parser.add_argument("--realtime", required=True, help="Historical T410 realtime CSV")
    parser.add_argument("--schedule", required=True, help="Combined T410 static schedule CSV")
    parser.add_argument("--shapes", required=True, help="Combined T410 shapes CSV")
    parser.add_argument("--output", default=str(PROCESSED_DIR), help="Output directory (default: data/processed)")
    args = parser.parse_args()
    matches, diagnostics = run_replay(args.realtime, args.schedule, args.shapes, args.output)
    matched = int(matches.match_status.eq("matched").sum()) if not matches.empty else 0
    total = len(matches)
    print(f"Scheduled stop instances: {total}")
    print(f"Matched stop instances: {matched}")
    print(f"Matching rate: {matched / total * 100:.2f}%" if total else "Matching rate: n/a")
    print(f"Journey groups: {len(diagnostics)}")
    print(f"Outputs saved to: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
