
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from config.settings import DB_PATH  # noqa: E402

STATION_STOP_ID = "KG26"
RAIL_ROUTE_ID = "KGL"
TIMEZONE = "Asia/Kuala_Lumpur"

TRANSFER_STOPS = {
    "12001826": ("MRT TAMAN CONNAUGHT PINTU A", 2.5),
    "12001852": ("MRT TAMAN CONNAUGHT PINTU B", 4.25),
}

MIN_RESIDUAL_SAMPLE = 30
MIN_UNIQUE_JOURNEYS = 20
BOOTSTRAP_REPLICATES = 1000
CONFIDENCE = 0.95


def wilson_interval(successes: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054
    p = successes / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def cluster_bootstrap(
    pool: pd.DataFrame, threshold: float, seed: int
) -> tuple[float, float]:
    groups = [
        g["arrival_residual_min"].dropna().to_numpy(dtype=float)
        for _, g in pool.groupby("journey_cluster")
    ]
    groups = [g for g in groups if len(g)]

    if len(groups) < 2:
        return (float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    estimates = np.empty(BOOTSTRAP_REPLICATES)

    for i in range(BOOTSTRAP_REPLICATES):
        selected = rng.integers(0, len(groups), size=len(groups))
        sample = np.concatenate([groups[j] for j in selected])
        estimates[i] = np.mean(sample > threshold)

    return (
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    )


def ensure_walking_assumptions(conn: sqlite3.Connection) -> None:
    now = (
        datetime.now(ZoneInfo(TIMEZONE))
        .astimezone(ZoneInfo("UTC"))
        .isoformat(timespec="seconds")
    )
    today = datetime.now(ZoneInfo(TIMEZONE)).date().isoformat()

    for stop_id, (name, minutes) in TRANSFER_STOPS.items():
        row = conn.execute(
            """
            SELECT 1
            FROM walking_time_config
            WHERE transfer_stop_id=? AND is_active=1
            LIMIT 1
            """,
            (stop_id,),
        ).fetchone()

        if row is None:
            conn.execute(
                """
                INSERT INTO walking_time_config
                (
                    transfer_stop_id,
                    transfer_stop_name,
                    walking_time_min,
                    method,
                    is_active,
                    effective_from,
                    effective_to,
                    updated_at_utc,
                    notes
                )
                VALUES (?, ?, ?, 'research_based_assumption', 1, ?, NULL, ?, ?)
                """,
                (
                    stop_id,
                    name,
                    minutes,
                    today,
                    now,
                    "Provisional walking-time assumption based on online research; not field-measured.",
                ),
            )


def load_walking_times(
    conn: sqlite3.Connection, service_date: str
) -> dict[str, tuple[str, float, str]]:
    rows = conn.execute(
        """
        SELECT
            transfer_stop_id,
            transfer_stop_name,
            walking_time_min,
            method
        FROM walking_time_config
        WHERE is_active=1
          AND effective_from <= ?
          AND (effective_to IS NULL OR effective_to >= ?)
        ORDER BY updated_at_utc DESC
        """,
        (service_date, service_date),
    ).fetchall()

    result = {}

    for stop_id, name, minutes, method in rows:
        result.setdefault(
            str(stop_id),
            (str(name), float(minutes), str(method)),
        )

    missing = sorted(set(TRANSFER_STOPS) - set(result))

    if missing:
        raise RuntimeError(
            "Missing active walking_time_config for transfer stop(s): "
            + ", ".join(missing)
            + ". Re-run with --seed-walking-assumptions "
            "to insert the research-based walking-time assumptions."
        )

    return result


def choose_calibration_version(
    conn: sqlite3.Connection,
    model_version: str,
    requested: str | None,
) -> str | None:
    if requested:
        return requested

    row = conn.execute(
        """
        SELECT calibration_version
        FROM forecast_residual_calibration
        WHERE model_version=?
        ORDER BY imported_at_utc DESC
        LIMIT 1
        """,
        (model_version,),
    ).fetchone()

    return str(row[0]) if row else None


def residual_pool(
    conn: sqlite3.Connection,
    version: str,
    stop_id: str,
    horizon: int,
) -> tuple[pd.DataFrame, str]:
    cols = "arrival_residual_min, journey_cluster"

    stop = pd.read_sql_query(
        f"""
        SELECT {cols}
        FROM forecast_residual_calibration
        WHERE calibration_version=?
          AND stop_id=?
          AND forecast_horizon=?
        """,
        conn,
        params=(version, stop_id, horizon),
    )

    if (
        len(stop) >= MIN_RESIDUAL_SAMPLE
        and stop.journey_cluster.nunique() >= MIN_UNIQUE_JOURNEYS
    ):
        return stop, "same_stop_same_horizon"

    route = pd.read_sql_query(
        f"""
        SELECT {cols}
        FROM forecast_residual_calibration
        WHERE calibration_version=?
          AND forecast_horizon=?
        """,
        conn,
        params=(version, horizon),
    )

    if (
        len(route) >= MIN_RESIDUAL_SAMPLE
        and route.journey_cluster.nunique() >= MIN_UNIQUE_JOURNEYS
    ):
        return route, "route_wide_same_horizon_fallback"

    return (
        pd.DataFrame(
            columns=["arrival_residual_min", "journey_cluster"]
        ),
        "insufficient_calibration_sample",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--date",
        help="Local service date YYYY-MM-DD; defaults to today in Kuala Lumpur.",
    )
    parser.add_argument(
        "--calibration-version",
        help="Use a specific imported calibration_version.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Calculate and print results without inserting rows.",
    )
    parser.add_argument(
        "--seed-walking-assumptions",
        action="store_true",
        help="Insert the research-based walking-time assumptions if missing.",
    )

    args = parser.parse_args()

    service_date = (
        args.date
        or datetime.now(ZoneInfo(TIMEZONE)).date().isoformat()
    )
    pd.Timestamp(service_date)  # validate date format

    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row

    try:
        if args.seed_walking_assumptions:
            if args.dry_run:
                raise RuntimeError(
                    "Cannot seed walking-time assumptions during --dry-run; "
                    "remove --dry-run to apply the explicit seed."
                )

            ensure_walking_assumptions(conn)
            conn.commit()

            print(
                "Inserted missing research-based walking-time assumptions "
                "(existing active values preserved)."
            )
            print(
                "SEED ONLY: no transfer-risk estimates were calculated or inserted."
            )
            return 0

        walking = load_walking_times(conn, service_date)

        forecasts = pd.read_sql_query(
            """
            SELECT
                f.forecast_id,
                f.collection_date,
                f.trip_id,
                f.vehicle_id,
                f.model_version,
                f.created_at_utc,
                s.forecast_horizon,
                s.stop_id,
                s.stop_name,
                s.predicted_arrival_local
            FROM forecasts f
            JOIN forecast_steps s ON s.forecast_id=f.forecast_id
            WHERE f.route_id='T410'
              AND f.status='completed'
              AND f.collection_date=?
              AND s.stop_id IN ('12001826','12001852')
              AND s.predicted_arrival_local IS NOT NULL
            ORDER BY
                f.created_at_utc,
                f.forecast_id,
                s.forecast_horizon
            """,
            conn,
            params=(service_date,),
        )

        print(f"Database: {DB_PATH}")
        print(f"Service date: {service_date}")
        print(f"Forecast transfer-stop rows: {len(forecasts)}")

        if forecasts.empty:
            print(
                "No completed T410 forecasts for the selected date "
                "and configured transfer stops."
            )
            return 0

        rail = pd.read_sql_query(
            """
            SELECT
                direction_id,
                nominal_departure_local,
                headway_minutes,
                service_id,
                trip_headsign
            FROM rail_departure_opportunities
            WHERE service_date=?
              AND station_stop_id=?
              AND route_id=?
            ORDER BY direction_id, nominal_departure_local
            """,
            conn,
            params=(service_date, STATION_STOP_ID, RAIL_ROUTE_ID),
        )

        if rail.empty:
            raise RuntimeError(
                f"No nominal rail departures found for {service_date}; "
                "check imported timetable date coverage."
            )

        rail["nominal_departure_local"] = pd.to_datetime(
            rail.nominal_departure_local,
            errors="coerce",
        )

        # Existing risk rows are keyed through assumptions_json because
        # the legacy table has no forecast_id, forecast_horizon,
        # or direction_id columns.
        existing = set()

        try:
            for (raw,) in conn.execute(
                """
                SELECT assumptions_json
                FROM transfer_risk_estimates
                WHERE collection_date=?
                """,
                (service_date,),
            ):
                meta = json.loads(raw or "{}")

                if meta.get("calculator_key"):
                    existing.add(meta["calculator_key"])

        except (sqlite3.Error, json.JSONDecodeError):
            pass

        calculated_at = datetime.now(
            ZoneInfo("UTC")
        ).isoformat(timespec="seconds")

        output = []
        skipped_existing = 0

        for row in forecasts.itertuples(index=False):
            stop_id = str(row.stop_id)
            stop_name, walk_min, walk_method = walking[stop_id]

            predicted_bus = pd.to_datetime(
                row.predicted_arrival_local,
                errors="coerce",
            )

            if pd.isna(predicted_bus):
                continue

            platform_arrival = predicted_bus + pd.Timedelta(
                minutes=walk_min
            )

            day_rail = rail.copy()

            for direction_id in sorted(day_rail.direction_id.unique()):
                direction_rows = day_rail[
                    day_rail.direction_id == direction_id
                ]

                later = direction_rows[
                    direction_rows.nominal_departure_local
                    > platform_arrival
                ]

                train = later.iloc[0] if not later.empty else None

                buffer = (
                    (
                        train.nominal_departure_local
                        - platform_arrival
                    ).total_seconds()
                    / 60
                    if train is not None
                    else None
                )

                version = choose_calibration_version(
                    conn,
                    str(row.model_version),
                    args.calibration_version,
                )

                if train is None:
                    probability = ci_low = ci_high = None
                    n = journeys = 0
                    pool_source = "no_nominal_train_in_service_day"
                    interval_method = None
                    status = "no_later_nominal_train"

                elif not version:
                    probability = ci_low = ci_high = None
                    n = journeys = 0
                    pool_source = "no_calibration_version_for_model"
                    interval_method = None
                    status = "calibration_not_imported"

                else:
                    pool, pool_source = residual_pool(
                        conn,
                        version,
                        stop_id,
                        int(row.forecast_horizon),
                    )

                    n = len(pool)
                    journeys = (
                        int(pool.journey_cluster.nunique())
                        if n
                        else 0
                    )

                    if pool.empty:
                        probability = ci_low = ci_high = None
                        interval_method = None
                        status = "insufficient_calibration_sample"

                    else:
                        residuals = (
                            pool.arrival_residual_min
                            .astype(float)
                            .to_numpy()
                        )

                        successes = int(
                            np.sum(residuals > float(buffer))
                        )
                        probability = successes / n

                        if journeys == n:
                            ci_low, ci_high = wilson_interval(
                                successes,
                                n,
                            )
                            interval_method = "Wilson score interval"

                        else:
                            ci_low, ci_high = cluster_bootstrap(
                                pool,
                                float(buffer),
                                seed=(
                                    42
                                    + int(row.forecast_horizon)
                                    + int(direction_id)
                                ),
                            )
                            interval_method = "journey-cluster bootstrap"

                        status = "estimated"

                key = (
                    f"{row.forecast_id}|{stop_id}|"
                    f"{int(row.forecast_horizon)}|{int(direction_id)}"
                )

                if key in existing:
                    skipped_existing += 1
                    continue

                metadata = {
                    "calculator_key": key,
                    "forecast_id": str(row.forecast_id),
                    "forecast_horizon": int(row.forecast_horizon),
                    "direction_id": int(direction_id),
                    "station_stop_id": STATION_STOP_ID,
                    "rail_route_id": RAIL_ROUTE_ID,
                    "nominal_headway_min": (
                        float(train.headway_minutes)
                        if train is not None
                        else None
                    ),
                    "nominal_service_id": (
                        str(train.service_id)
                        if train is not None
                        else None
                    ),
                    "nominal_trip_headsign": (
                        str(train.trip_headsign)
                        if train is not None
                        else None
                    ),
                    "calibration_residual_count": n,
                    "calibration_unique_journeys": journeys,
                    "residual_pool_source": pool_source,
                    "interval_method": interval_method,
                    "probability_ci_lower_95": ci_low,
                    "probability_ci_upper_95": ci_high,
                    "probability_status": status,
                    "walking_time_method": walk_method,
                    "train_time_basis": "nominal_frequency_derived_not_live",
                    "probability_definition": (
                        "empirical proportion of calibration arrival "
                        "residuals greater than transfer buffer"
                    ),
                    "calibration_version": version,
                }

                output.append(
                    {
                        "calculated_at_utc": calculated_at,
                        "collection_date": service_date,
                        "trip_id": row.trip_id,
                        "vehicle_id": row.vehicle_id,
                        "transfer_stop_id": stop_id,
                        "transfer_stop_name": stop_name,
                        "predicted_bus_arrival_local": (
                            predicted_bus.isoformat(sep=" ")
                        ),
                        "predicted_platform_arrival_local": (
                            platform_arrival.isoformat(sep=" ")
                        ),
                        "nominal_train_departure_local": (
                            train.nominal_departure_local.isoformat(sep=" ")
                            if train is not None
                            else None
                        ),
                        "walking_time_min": walk_min,
                        "transfer_buffer_min": buffer,
                        "estimated_miss_probability": probability,
                        "sample_count": n,
                        "calibration_version": version,
                        "model_version": str(row.model_version),
                        "risk_method": "empirical_residual_exceedance",
                        "assumptions_json": json.dumps(
                            metadata,
                            ensure_ascii=False,
                        ),
                    }
                )

        print(f"Risk scenarios calculated: {len(output)}")
        print(f"Already present (skipped): {skipped_existing}")

        if output:
            summary = pd.DataFrame(output)

            print("Probability status counts:")
            print(
                summary.assumptions_json
                .map(
                    lambda x: json.loads(x)["probability_status"]
                )
                .value_counts()
                .to_string()
            )

            print("Preview:")
            print(
                summary[
                    [
                        "trip_id",
                        "transfer_stop_id",
                        "predicted_bus_arrival_local",
                        "nominal_train_departure_local",
                        "transfer_buffer_min",
                        "estimated_miss_probability",
                        "sample_count",
                    ]
                ]
                .head(12)
                .to_string(index=False)
            )

        if args.dry_run:
            print(
                "DRY RUN: database was not modified by risk calculation."
            )
            return 0

        if output:
            conn.executemany(
                """
                INSERT INTO transfer_risk_estimates
                (
                    calculated_at_utc,
                    collection_date,
                    trip_id,
                    vehicle_id,
                    transfer_stop_id,
                    transfer_stop_name,
                    predicted_bus_arrival_local,
                    predicted_platform_arrival_local,
                    nominal_train_departure_local,
                    walking_time_min,
                    transfer_buffer_min,
                    estimated_miss_probability,
                    sample_count,
                    calibration_version,
                    model_version,
                    risk_method,
                    assumptions_json
                )
                VALUES
                (
                    :calculated_at_utc,
                    :collection_date,
                    :trip_id,
                    :vehicle_id,
                    :transfer_stop_id,
                    :transfer_stop_name,
                    :predicted_bus_arrival_local,
                    :predicted_platform_arrival_local,
                    :nominal_train_departure_local,
                    :walking_time_min,
                    :transfer_buffer_min,
                    :estimated_miss_probability,
                    :sample_count,
                    :calibration_version,
                    :model_version,
                    :risk_method,
                    :assumptions_json
                )
                """,
                output,
            )

            conn.commit()

        print(
            f"Inserted {len(output)} transfer-risk estimates "
            "into transfer_risk_estimates."
        )
        print(
            "Reminder: estimates are conditional on nominal train times "
            "and configured walking-time assumptions."
        )

        return 0

    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
