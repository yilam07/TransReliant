from __future__ import annotations

import numpy as np
import pandas as pd

OTP_TOLERANCE_MIN = 5
REFERENCE_QUANTILE = 0.90
WEIGHTS = {"SA": 0.25, "TC": 0.25, "OTP": 0.25, "DC": 0.25}
MIN_ARRIVAL_OBSERVATIONS_FLAG = 20
MIN_CONSECUTIVE_INTERVALS_FLAG = 10


def _safe_std(values: pd.Series) -> float:
    x = pd.to_numeric(values, errors="coerce").dropna()
    return float(x.std(ddof=1)) if len(x) >= 2 else np.nan


def _reference(values: pd.Series) -> float:
    x = pd.to_numeric(values, errors="coerce")
    x = x[np.isfinite(x) & (x > 0)]
    return float(x.quantile(REFERENCE_QUANTILE)) if len(x) else np.nan


def _inverse_scale(values: pd.Series, reference: float) -> pd.Series:
    if not np.isfinite(reference) or reference <= 0:
        return pd.Series(np.nan, index=values.index)
    x = pd.to_numeric(values, errors="coerce")
    return (1 - (x / reference).clip(0, 1)).clip(0, 1)


def build_reliability(data: pd.DataFrame) -> dict[str, pd.DataFrame | dict]:
    if data.empty:
        empty = pd.DataFrame()
        return {"trips": empty, "weekday": empty, "weekday_period": empty,
                "stops": empty, "stops_aggregated": empty, "context_summaries": {}, "metadata": {}}
    d = data.copy()
    d["collection_date"] = pd.to_datetime(d["collection_date"], errors="coerce").dt.normalize()
    d["stop_sequence"] = pd.to_numeric(d["stop_sequence"], errors="coerce")
    d["delay_min"] = pd.to_numeric(d["delay_min"], errors="coerce")
    d["scheduled_dt"] = pd.to_datetime(d["scheduled_arrival_local"], errors="coerce")
    d["actual_dt"] = pd.to_datetime(d["actual_arrival_local"], errors="coerce")
    d = d.dropna(subset=["collection_date", "trip_id", "stop_sequence", "delay_min", "scheduled_dt", "actual_dt"])
    if d.empty:
        empty = pd.DataFrame()
        return {"trips": empty, "weekday": empty, "weekday_period": empty, "stops": empty, "stops_aggregated": empty, "context_summaries": {}, "metadata": {}}

    keys = ["collection_date", "trip_id", "vehicle_id"]
    d = d.sort_values(keys + ["stop_sequence", "actual_dt", "operational_id"])
    d["previous_sequence"] = d.groupby(keys, dropna=False)["stop_sequence"].shift(1)
    d["sequence_gap"] = d["stop_sequence"] - d["previous_sequence"]
    d["observed_interval_min"] = d.groupby(keys, dropna=False)["actual_dt"].diff().dt.total_seconds() / 60
    d["scheduled_interval_min"] = d.groupby(keys, dropna=False)["scheduled_dt"].diff().dt.total_seconds() / 60
    d["travel_time_deviation_min"] = d["observed_interval_min"] - d["scheduled_interval_min"]
    intervals = d.loc[
        d["sequence_gap"].eq(1) & d["observed_interval_min"].gt(0) & d["scheduled_interval_min"].gt(0)
    ].copy()

    arrivals = d.groupby(keys, dropna=False).agg(
        arrival_observations=("delay_min", "count"),
        mean_delay_min=("delay_min", "mean"),
        mean_absolute_delay_min=("delay_min", lambda x: x.abs().mean()),
        delay_std_min=("delay_min", _safe_std),
        otp_5=("delay_min", lambda x: x.dropna().abs().le(OTP_TOLERANCE_MIN).mean()),
        median_delay_min=("delay_min", "median"),
    ).reset_index()
    interval_metrics = intervals.groupby(keys, dropna=False).agg(
        consecutive_interval_count=("travel_time_deviation_min", "count"),
        mean_travel_time_deviation_min=("travel_time_deviation_min", "mean"),
        travel_time_deviation_std_min=("travel_time_deviation_min", _safe_std),
        mean_absolute_travel_time_deviation_min=("travel_time_deviation_min", lambda x: x.abs().mean()),
    ).reset_index()
    trips = arrivals.merge(interval_metrics, on=keys, how="left")
    trips["consecutive_interval_count"] = trips["consecutive_interval_count"].fillna(0).astype(int)

    # Entire trip assigned to the scheduled hour of its first matched stop.
    first = d.sort_values(keys + ["stop_sequence"]).groupby(keys, dropna=False).head(1)[keys + ["scheduled_dt"]].copy()
    first["scheduled_period"] = first["scheduled_dt"].dt.hour.map(lambda h: f"{h:02d}:00–{(h+1)%24:02d}:00")
    first["day_of_week"] = first["collection_date"].dt.day_name()
    trips = trips.merge(first[keys + ["scheduled_period", "day_of_week"]], on=keys, how="left", validate="one_to_one")

    refs = {
        "mean_absolute_delay_min": _reference(trips["mean_absolute_delay_min"]),
        "travel_time_deviation_std_min": _reference(trips["travel_time_deviation_std_min"]),
        "delay_std_min": _reference(trips["delay_std_min"]),
    }
    trips["SA"] = _inverse_scale(trips["mean_absolute_delay_min"], refs["mean_absolute_delay_min"])
    trips["TC"] = _inverse_scale(trips["travel_time_deviation_std_min"], refs["travel_time_deviation_std_min"])
    trips["OTP"] = trips["otp_5"].clip(0, 1)
    trips["DC"] = _inverse_scale(trips["delay_std_min"], refs["delay_std_min"])
    trips["composite_score"] = 100 * sum(WEIGHTS[k] * trips[k] for k in WEIGHTS)
    trips.loc[trips[list(WEIGHTS)].isna().any(axis=1), "composite_score"] = np.nan
    trips["meets_sample_flags"] = (
        trips["arrival_observations"].ge(MIN_ARRIVAL_OBSERVATIONS_FLAG)
        & trips["consecutive_interval_count"].ge(MIN_CONSECUTIVE_INTERVALS_FLAG)
    )
    trips["score_status"] = np.select(
        [trips["composite_score"].isna(), ~trips["meets_sample_flags"]],
        ["Not calculated: indicator unavailable", "Calculated: below provisional sample flags"],
        default="Calculated: meets provisional sample flags",
    )

    def aggregate_level(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
        return frame.groupby(group_cols, dropna=False).agg(
            total_trip_groups=("trip_id", "size"),
            trips_with_score=("composite_score", "count"),
            unweighted_score=("composite_score", "mean"),
            median_score=("composite_score", "median"),
            arrival_weighted_score=("composite_score", lambda x: np.nan),
            matched_arrivals=("arrival_observations", "sum"),
        ).reset_index()

    def weighted_score(g: pd.DataFrame) -> float:
        v = g[["composite_score", "arrival_observations"]].dropna()
        return float(np.average(v.composite_score, weights=v.arrival_observations)) if len(v) and v.arrival_observations.sum() else np.nan

    weekday = trips.groupby("day_of_week", dropna=True).apply(
        lambda g: pd.Series({
            "total_trip_groups": len(g),
            "trips_with_score": g.composite_score.notna().sum(),
            "unweighted_score": g.composite_score.mean(),
            "arrival_weighted_score": weighted_score(g),
            "median_score": g.composite_score.median(),
            "matched_arrivals": g.arrival_observations.sum(),
        }), include_groups=False
    ).reset_index()
    weekday_period = trips.groupby(["day_of_week", "scheduled_period"], dropna=True).apply(
        lambda g: pd.Series({
            "total_trip_groups": len(g),
            "trips_with_score": g.composite_score.notna().sum(),
            "unweighted_score": g.composite_score.mean(),
            "arrival_weighted_score": weighted_score(g),
            "median_score": g.composite_score.median(),
            "matched_arrivals": g.arrival_observations.sum(),
        }), include_groups=False
    ).reset_index()
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday["day_of_week"] = pd.Categorical(weekday.day_of_week, weekday_order, ordered=True)
    weekday = weekday.sort_values("day_of_week")
    weekday_period["day_of_week"] = pd.Categorical(weekday_period.day_of_week, weekday_order, ordered=True)
    weekday_period = weekday_period.sort_values(["day_of_week", "scheduled_period"])

    # Context attributes are descriptive only; they do not enter SA/TC/OTP/DC
    context_cols = [c for c in (
        "rainfall", "rain_mm", "weather_category", "weather_source",
        "public_holiday", "school_holiday"
    ) if c in d.columns]
    if context_cols:
        context = d.groupby(keys, dropna=False)[context_cols].agg(
            {c: (lambda s: s.dropna().iloc[0] if not s.dropna().empty else np.nan)
             if c in ("weather_category", "weather_source", "public_holiday", "school_holiday")
             else "mean" for c in context_cols}
        ).reset_index()
        trips = trips.merge(context, on=keys, how="left", validate="one_to_one")

    # Default stop view: aggregate across the selected date range and filters
    stop_data = d.merge(first[keys + ["scheduled_period", "day_of_week"]], on=keys, how="left")
    stop_group_cols = ["stop_sequence", "stop_id", "stop_name"]
    stop_aggregated = stop_data.groupby(stop_group_cols, dropna=True).agg(
        matched_arrival_observations=("delay_min", "count"),
        distinct_trips=("trip_id", "nunique"),
        mean_absolute_delay_min=("delay_min", lambda x: x.abs().mean()),
        mean_delay_min=("delay_min", "mean"),
        delay_std_min=("delay_min", _safe_std),
        otp_5=("delay_min", lambda x: x.dropna().abs().le(OTP_TOLERANCE_MIN).mean()),
    ).reset_index()
    stop_aggregated["otp_5_percent"] = stop_aggregated["otp_5"] * 100

    # Existing weekday/period stop breakdown remains available as an optional detail
    stops = stop_data.groupby(["day_of_week", "scheduled_period", "stop_sequence", "stop_id", "stop_name"], dropna=True).agg(
        matched_arrival_observations=("delay_min", "count"),
        distinct_trips=("trip_id", "nunique"),
        mean_absolute_delay_min=("delay_min", lambda x: x.abs().mean()),
        mean_delay_min=("delay_min", "mean"),
        delay_std_min=("delay_min", _safe_std),
        otp_5=("delay_min", lambda x: x.dropna().abs().le(OTP_TOLERANCE_MIN).mean()),
    ).reset_index()
    stops["otp_5_percent"] = stops["otp_5"] * 100

    # Context summaries use trip-level values and expose sample counts
    context_summaries = {}
    for context_col in ("weather_category", "public_holiday", "school_holiday"):
        if context_col in trips.columns:
            context_summaries[context_col] = trips.groupby(context_col, dropna=False).agg(
                trip_groups=("trip_id", "size"),
                mean_composite_score=("composite_score", "mean"),
                mean_delay_min=("mean_delay_min", "mean"),
                otp_5=("OTP", "mean"),
            ).reset_index()
    metadata = {
        "weights": WEIGHTS,
        "references": refs,
        "reference_quantile": REFERENCE_QUANTILE,
        "otp_tolerance_min": OTP_TOLERANCE_MIN,
        "min_arrival_observations_flag": MIN_ARRIVAL_OBSERVATIONS_FLAG,
        "min_consecutive_intervals_flag": MIN_CONSECUTIVE_INTERVALS_FLAG,
        "score_definition": "0-100 composite reliability index; not a probability",
    }
    return {"trips": trips, "weekday": weekday, "weekday_period": weekday_period,
            "stops": stops, "stops_aggregated": stop_aggregated,
            "context_summaries": context_summaries, "metadata": metadata}
