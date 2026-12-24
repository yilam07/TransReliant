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
from historical_dataset_builder import build_dataset, CURRENT_EXPERIMENT_VERSION  # noqa: E402

OTP_TOLERANCE_MIN = 5
MIN_ARRIVAL_OBSERVATIONS_FLAG = 20
MIN_CONSECUTIVE_INTERVALS_FLAG = 10
REFERENCE_QUANTILE = 0.90
WEIGHTS = {"SA": 0.25, "TC": 0.25, "OTP": 0.25, "DC": 0.25}
METHODOLOGY_VERSION = "T410_historical_reliability_v1"


def safe_std(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.std(ddof=1)) if len(values) >= 2 else np.nan


def positive_quantile_reference(series: pd.Series, q: float = REFERENCE_QUANTILE) -> float:
    values = pd.to_numeric(series, errors="coerce")
    values = values[np.isfinite(values) & (values > 0)]
    if values.empty:
        return np.nan
    ref = float(values.quantile(q))
    return ref if ref > 0 else np.nan


def inverse_reference_scale(series: pd.Series, reference: float) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if not np.isfinite(reference) or reference <= 0:
        return pd.Series(np.nan, index=series.index)
    return (1 - (values / reference).clip(lower=0, upper=1)).clip(0, 1)


def aggregate_arrivals(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return (
        df.groupby(keys, dropna=False, observed=True)
        .agg(
            arrival_observations=("delay_min", "count"),
            mean_delay_min=("delay_min", "mean"),
            mean_absolute_delay_min=("delay_min", lambda x: x.abs().mean()),
            delay_std_min=("delay_min", safe_std),
            otp_5=("delay_min", lambda x: x.dropna().abs().le(OTP_TOLERANCE_MIN).mean()),
            median_delay_min=("delay_min", "median"),
        )
        .reset_index()
    )


def aggregate_intervals(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=keys + [
            "consecutive_interval_count", "mean_travel_time_deviation_min",
            "travel_time_deviation_std_min", "mean_absolute_travel_time_deviation_min"
        ])
    return (
        df.groupby(keys, dropna=False, observed=True)
        .agg(
            consecutive_interval_count=("travel_time_deviation_min", "count"),
            mean_travel_time_deviation_min=("travel_time_deviation_min", "mean"),
            travel_time_deviation_std_min=("travel_time_deviation_min", safe_std),
            mean_absolute_travel_time_deviation_min=("travel_time_deviation_min", lambda x: x.abs().mean()),
        )
        .reset_index()
    )


def weighted_mean(group: pd.DataFrame, value_col: str, weight_col: str) -> float:
    valid = group[[value_col, weight_col]].dropna()
    valid = valid.loc[valid[weight_col] > 0]
    if valid.empty:
        return np.nan
    return float(np.average(valid[value_col], weights=valid[weight_col]))


def aggregate_trip_scores(data: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    all_groups = (
        data.groupby(keys, dropna=False, observed=True)
        .agg(
            total_trip_groups=("trip_id", "size"),
            trips_with_score=("reliability_score", "count"),
            total_matched_arrivals=("arrival_observations", "sum"),
            mean_arrivals_per_trip=("arrival_observations", "mean"),
        )
        .reset_index()
    )
    scored = data.loc[data["reliability_score"].notna()].copy()
    if scored.empty:
        result = all_groups.copy()
        for c in ["mean_trip_reliability_score", "arrival_weighted_trip_reliability_score", "median_trip_reliability_score", "std_trip_reliability_score"]:
            result[c] = np.nan
    else:
        summaries = (
            scored.groupby(keys, dropna=False, observed=True)
            .apply(lambda g: pd.Series({
                "mean_trip_reliability_score": g["reliability_score"].mean(),
                "arrival_weighted_trip_reliability_score": weighted_mean(g, "reliability_score", "arrival_observations"),
                "median_trip_reliability_score": g["reliability_score"].median(),
                "std_trip_reliability_score": g["reliability_score"].std(ddof=1),
            }), include_groups=False)
            .reset_index()
        )
        result = all_groups.merge(summaries, on=keys, how="left")
    result["trip_score_coverage"] = result["trips_with_score"] / result["total_trip_groups"]
    return result


def calculate_reliability(processed_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    processed_dir = Path(processed_dir)
    operational_path = processed_dir / "t410_reliability_operational_dataset.csv"
    intervals_path = processed_dir / "t410_reliability_consecutive_intervals.csv"
    trip_schedule_path = processed_dir / "t410_reliability_trip_schedule.csv"

    matched = pd.read_csv(operational_path, low_memory=False)
    intervals = pd.read_csv(intervals_path, low_memory=False)
    trip_schedule = pd.read_csv(trip_schedule_path, low_memory=False)
    if matched.empty:
        raise RuntimeError("No GPS-observed matched arrivals are available for reliability assessment.")

    matched["collection_date"] = pd.to_datetime(matched["collection_date"], errors="coerce").dt.normalize()
    matched["stop_sequence"] = pd.to_numeric(matched["stop_sequence"], errors="coerce")
    matched["delay_min"] = pd.to_numeric(matched["delay_min"], errors="coerce")
    intervals["collection_date"] = pd.to_datetime(intervals["collection_date"], errors="coerce").dt.normalize()
    for col in ["travel_time_deviation_min"]:
        intervals[col] = pd.to_numeric(intervals[col], errors="coerce")
    for col in ["scheduled_trip_start_dt"]:
        trip_schedule[col] = pd.to_datetime(trip_schedule[col], errors="coerce")

    trip_keys = ["collection_date", "trip_id", "vehicle_id"]
    period_keys = ["collection_date"]
    if "direction_id" in matched and matched["direction_id"].notna().nunique() > 1:
        period_keys.append("direction_id")
    if "shape_id" in matched and matched["shape_id"].notna().nunique() > 1:
        period_keys.append("shape_id")
    for c in ["direction_id", "shape_id"]:
        if c in matched.columns and c not in trip_keys and matched[c].notna().nunique() > 1:
            trip_keys.append(c)

    period_arrival = aggregate_arrivals(matched, period_keys)
    period_intervals = aggregate_intervals(intervals, period_keys)
    period_metrics = period_arrival.merge(period_intervals, on=period_keys, how="left")
    trip_arrival = aggregate_arrivals(matched, trip_keys)
    trip_intervals = aggregate_intervals(intervals, trip_keys)
    trip_metrics_07 = trip_arrival.merge(trip_intervals, on=trip_keys, how="left")

    # Daily operating-period references and scores.
    period_metrics["arrival_sample_sufficient"] = period_metrics["arrival_observations"] >= MIN_ARRIVAL_OBSERVATIONS_FLAG
    period_metrics["interval_sample_sufficient"] = period_metrics["consecutive_interval_count"].fillna(0) >= MIN_CONSECUTIVE_INTERVALS_FLAG
    period_metrics["score_sample_sufficient"] = period_metrics["arrival_sample_sufficient"] & period_metrics["interval_sample_sufficient"]
    refs_07 = {
        "mean_absolute_delay_min": positive_quantile_reference(period_metrics["mean_absolute_delay_min"]),
        "travel_time_deviation_std_min": positive_quantile_reference(period_metrics["travel_time_deviation_std_min"]),
        "delay_std_min": positive_quantile_reference(period_metrics["delay_std_min"]),
    }
    period_metrics["SA"] = inverse_reference_scale(period_metrics["mean_absolute_delay_min"], refs_07["mean_absolute_delay_min"])
    period_metrics["TC"] = inverse_reference_scale(period_metrics["travel_time_deviation_std_min"], refs_07["travel_time_deviation_std_min"])
    period_metrics["OTP"] = pd.to_numeric(period_metrics["otp_5"], errors="coerce").clip(0, 1)
    period_metrics["DC"] = inverse_reference_scale(period_metrics["delay_std_min"], refs_07["delay_std_min"])
    period_metrics["reliability_score"] = 100 * sum(
        WEIGHTS[k] * period_metrics[k] for k in ["SA", "TC", "OTP", "DC"]
    )
    period_metrics.loc[period_metrics[["SA", "TC", "OTP", "DC"]].isna().any(axis=1), "reliability_score"] = np.nan

    # Trip-level indicators, references, scores and hierarchy.
    trip_metrics = trip_arrival.merge(trip_intervals, on=trip_keys, how="left")
    trip_metrics["consecutive_interval_count"] = trip_metrics["consecutive_interval_count"].fillna(0).astype(int)
    trip_metrics["meets_both_provisional_flags"] = (
        (trip_metrics["arrival_observations"] >= MIN_ARRIVAL_OBSERVATIONS_FLAG)
        & (trip_metrics["consecutive_interval_count"] >= MIN_CONSECUTIVE_INTERVALS_FLAG)
    )
    refs_08 = {
        "mean_absolute_delay_min": positive_quantile_reference(trip_metrics["mean_absolute_delay_min"]),
        "travel_time_deviation_std_min": positive_quantile_reference(trip_metrics["travel_time_deviation_std_min"]),
        "delay_std_min": positive_quantile_reference(trip_metrics["delay_std_min"]),
    }
    trip_metrics["SA"] = inverse_reference_scale(trip_metrics["mean_absolute_delay_min"], refs_08["mean_absolute_delay_min"])
    trip_metrics["TC"] = inverse_reference_scale(trip_metrics["travel_time_deviation_std_min"], refs_08["travel_time_deviation_std_min"])
    trip_metrics["OTP"] = pd.to_numeric(trip_metrics["otp_5"], errors="coerce").clip(0, 1)
    trip_metrics["DC"] = inverse_reference_scale(trip_metrics["delay_std_min"], refs_08["delay_std_min"])
    trip_metrics["reliability_score"] = 100 * sum(WEIGHTS[k] * trip_metrics[k] for k in ["SA", "TC", "OTP", "DC"])
    trip_metrics.loc[trip_metrics[["SA", "TC", "OTP", "DC"]].isna().any(axis=1), "reliability_score"] = np.nan
    trip_metrics["score_status"] = np.select(
        [trip_metrics["reliability_score"].isna(), ~trip_metrics["meets_both_provisional_flags"]],
        ["Not calculated: one or more indicators unavailable", "Calculated: below one or more provisional sample flags"],
        default="Calculated: meets both provisional sample flags",
    )

    trip_schedule["collection_date"] = pd.to_datetime(trip_schedule["collection_date"], errors="coerce").dt.normalize()
    trip_metrics = trip_metrics.merge(
        trip_schedule[trip_keys + ["scheduled_trip_start_dt", "scheduled_start_hour", "scheduled_period", "day_of_week"]],
        on=trip_keys, how="left", validate="one_to_one",
    )

    # Assign trip-level context using the modal observed weather category and
    # mean observed hourly rainfall. Holiday flags are date-level and use max.
    context_columns = [c for c in [
        "weather_category", "rainfall_mm", "weather_source",
        "public_holiday", "school_holiday",
        "public_holiday_name", "school_holiday_name",
    ] if c in matched.columns]
    if context_columns:
        context_agg = {}
        if "weather_category" in context_columns:
            context_agg["weather_category"] = ("weather_category", lambda s: s.dropna().mode().iloc[0] if not s.dropna().empty else np.nan)
        if "rainfall_mm" in context_columns:
            context_agg["mean_rainfall_mm"] = ("rainfall_mm", "mean")
            context_agg["rainy_arrival_share"] = ("rainfall_mm", lambda s: float((pd.to_numeric(s, errors="coerce").fillna(0) > 0).mean()) if len(s) else np.nan)
        if "weather_source" in context_columns:
            context_agg["weather_sources"] = ("weather_source", lambda s: ", ".join(sorted(s.dropna().astype(str).unique())))
        for flag in ("public_holiday", "school_holiday"):
            if flag in context_columns:
                context_agg[flag] = (flag, lambda s: int(pd.to_numeric(s, errors="coerce").fillna(0).max()))
        for label in ("public_holiday_name", "school_holiday_name"):
            if label in context_columns:
                context_agg[label] = (label, lambda s: ", ".join(sorted(s.dropna().astype(str).unique())) if s.notna().any() else None)
        trip_context = matched.groupby(trip_keys, dropna=False).agg(**context_agg).reset_index()
        trip_metrics = trip_metrics.merge(trip_context, on=trip_keys, how="left", validate="one_to_one")
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday_metrics = aggregate_trip_scores(trip_metrics.dropna(subset=["day_of_week"]), ["day_of_week"])
    weekday_period_metrics = aggregate_trip_scores(trip_metrics.dropna(subset=["day_of_week", "scheduled_period"]), ["day_of_week", "scheduled_period"])
    weekday_metrics["day_of_week"] = pd.Categorical(weekday_metrics["day_of_week"], categories=weekday_order, ordered=True)
    weekday_metrics = weekday_metrics.sort_values("day_of_week")
    weekday_period_metrics["day_of_week"] = pd.Categorical(weekday_period_metrics["day_of_week"], categories=weekday_order, ordered=True)
    weekday_period_metrics = weekday_period_metrics.sort_values(["day_of_week", "scheduled_period"])

    # Stop-level descriptive indicators; do not assign trip composite scores to stops.
    trip_period = trip_schedule[trip_keys + ["scheduled_period", "day_of_week"]]
    matched_with_period = matched.merge(trip_period, on=trip_keys, how="left", validate="many_to_one")

    def make_stop_summary(data: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        result = (
            data.groupby(keys, dropna=False, observed=True)
            .agg(
                matched_arrival_observations=("delay_min", "count"),
                distinct_trips=("trip_id", "nunique"),
                mean_absolute_delay_min=("delay_min", lambda x: x.abs().mean()),
                mean_delay_min=("delay_min", "mean"),
                delay_std_min=("delay_min", safe_std),
                otp_5=("delay_min", lambda x: x.dropna().abs().le(OTP_TOLERANCE_MIN).mean()),
            ).reset_index()
        )
        result["otp_5_percent"] = result["otp_5"] * 100
        return result

    stop_identity = ["stop_sequence", "stop_id", "stop_name"]
    stop_metrics = make_stop_summary(
        matched_with_period.dropna(subset=["day_of_week", "scheduled_period"]),
        ["day_of_week", "scheduled_period"] + stop_identity,
    )
    stop_metrics_aggregated = make_stop_summary(matched_with_period, stop_identity)
    stop_breakdown = make_stop_summary(
        matched_with_period.dropna(subset=["day_of_week", "scheduled_period"]),
        ["day_of_week", "scheduled_period"] + stop_identity,
    )

    # Contextual arrival-level summaries support weather/holiday dashboard charts.
    context_summary_frames = []
    for context_col in ("weather_category", "public_holiday", "school_holiday"):
        if context_col not in matched_with_period:
            continue
        temp = matched_with_period.copy()
        if context_col in {"public_holiday", "school_holiday"}:
            temp[context_col] = temp[context_col].map({0: "No", 1: "Yes"}).fillna("Unknown")
        else:
            temp[context_col] = temp[context_col].fillna("Unknown")
        summary = (
            temp.groupby(context_col, dropna=False)
            .agg(
                matched_arrivals=("delay_min", "count"),
                distinct_trips=("trip_id", "nunique"),
                mean_delay_min=("delay_min", "mean"),
                mean_absolute_delay_min=("delay_min", lambda x: x.abs().mean()),
                otp_5=("delay_min", lambda x: x.dropna().abs().le(OTP_TOLERANCE_MIN).mean()),
            ).reset_index()
            .rename(columns={context_col: "context_value"})
        )
        summary.insert(0, "context_type", context_col)
        context_summary_frames.append(summary)
    context_summary = pd.concat(context_summary_frames, ignore_index=True) if context_summary_frames else pd.DataFrame()

    # Write the established reliability assessment output files.
    outputs = {
        "operating_period": processed_dir / "t410_reliability_score_operating_period.csv",
        "trip_level_07": processed_dir / "t410_reliability_score_trip_level.csv",
        "individual_trip": processed_dir / "t410_reliability_score_individual_trip.csv",
        "weekday": processed_dir / "t410_reliability_score_weekday_summary.csv",
        "weekday_period": processed_dir / "t410_reliability_score_weekday_period_summary.csv",
        "stop_level": processed_dir / "t410_reliability_stop_level_summary.csv",
        "stop_level_aggregated": processed_dir / "t410_reliability_stop_level_aggregated.csv",
        "stop_level_breakdown": processed_dir / "t410_reliability_stop_level_breakdown.csv",
        "context_arrivals": processed_dir / "t410_reliability_context_arrivals.csv",
        "context_summary": processed_dir / "t410_reliability_context_summary.csv",
        "metadata": processed_dir / "t410_reliability_trip_score_metadata.json",
    }
    period_metrics.to_csv(outputs["operating_period"], index=False)
    trip_metrics_07.to_csv(outputs["trip_level_07"], index=False)
    trip_metrics.to_csv(outputs["individual_trip"], index=False)
    weekday_metrics.to_csv(outputs["weekday"], index=False)
    weekday_period_metrics.to_csv(outputs["weekday_period"], index=False)
    stop_metrics.to_csv(outputs["stop_level"], index=False)
    stop_metrics_aggregated.to_csv(outputs["stop_level_aggregated"], index=False)
    stop_breakdown.to_csv(outputs["stop_level_breakdown"], index=False)
    matched_with_period.to_csv(outputs["context_arrivals"], index=False)
    context_summary.to_csv(outputs["context_summary"], index=False)

    metadata = {
        "methodology_version": METHODOLOGY_VERSION,
        "score_definition": "0-100 composite reliability index; not a probability",
        "source": "operational_stop_observations via historical_dataset_builder.py",
        "arrival_basis": "GPS-observed arrival proxy only; schedule-offset estimated arrivals and other matcher versions excluded",
        "components": {
            "SA": "1 - min(mean_absolute_delay_min / trip-level 90th-percentile reference, 1)",
            "TC": "1 - min(travel_time_deviation_std_min / trip-level 90th-percentile reference, 1); adjacent stop_sequence pairs only",
            "OTP": f"proportion of matched arrivals with absolute delay <= {OTP_TOLERANCE_MIN} minutes",
            "DC": "1 - min(delay_std_min / trip-level 90th-percentile reference, 1)",
        },
        "contextual_analysis": {
            "weather_join": "Hourly weather is matched to GPS observation hour; archive source is preferred, with other stored sources as fallback.",
            "calendar_join": "Public and school holiday flags are matched by collection_date using calendar_reference; the documented 2026-08-29 to 2026-09-06 school-holiday period is retained as an overlay.",
            "interpretation": "Weather and holiday outputs are descriptive comparisons only; they do not alter SA, TC, OTP, DC or the composite reliability formula.",
            "trip_context_assignment": "Trip weather category is the modal category across matched arrivals; mean rainfall is the trip mean; holiday flags are true if any matched arrival falls on a flagged date.",
        },
        "weights": WEIGHTS,
        "reference_quantile": REFERENCE_QUANTILE,
        "normalisation_references_operating_period": refs_07,
        "normalisation_references_trip_level": refs_08,
        "provisional_sample_flags": {
            "minimum_arrivals": MIN_ARRIVAL_OBSERVATIONS_FLAG,
            "minimum_consecutive_intervals": MIN_CONSECUTIVE_INTERVALS_FLAG,
            "used_as_exclusion_rule": False,
        },
        "trip_period_assignment": "Hourly period of earliest matched scheduled stop in stop-sequence order; entire trip assigned to that period.",
        "limitations": [
            "GPS-derived arrival time is a proxy, not independently verified physical arrival",
            "sample minimums are interpretation flags, not exclusion rules",
            "normalisation references are exploratory and should be fixed to a defined baseline for longitudinal comparisons",
            "stop-level outputs are descriptive and do not assign trip-level composite scores to individual stops",
        ],
        "outputs": {k: str(v) for k, v in outputs.items()},
    }
    outputs["metadata"].write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    return {
        "matched_arrivals": len(matched),
        "trip_groups": len(trip_metrics),
        "trip_scores_calculated": int(trip_metrics["reliability_score"].notna().sum()),
        "trip_groups_meeting_sample_flags": int(trip_metrics["meets_both_provisional_flags"].sum()),
        "weekday_groups": len(weekday_metrics),
        "weekday_period_groups": len(weekday_period_metrics),
        "stop_groups": len(stop_metrics_aggregated),
        "stop_breakdown_groups": len(stop_breakdown),
        "context_summary_groups": len(context_summary),
        "normalisation_references_trip_level": refs_08,
        "outputs": {k: str(v) for k, v in outputs.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite database path")
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR, help="Processed output directory")
    parser.add_argument("--experiment-version", default=CURRENT_EXPERIMENT_VERSION, help="Matcher version to include in reliability calculations")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Always refresh from the canonical SQLite table before calculating metrics.
    dataset_report = build_dataset(args.db, args.output_dir, args.experiment_version)
    result = calculate_reliability(args.output_dir)
    print(json.dumps({"dataset": dataset_report, "reliability": result}, indent=2, default=str))


if __name__ == "__main__":
    main()
