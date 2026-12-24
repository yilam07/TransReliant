from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = PROJECT_ROOT / "data" / "transit_reliant.db"
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "t410_rolling_origin_evaluation_rows.csv"
)

CALIBRATION_VERSION = "T410_RESIDUAL_V1"

REQUIRED_TABLE_COLUMNS = {
    "calibration_version",
    "model_version",
    "calibration_start_date",
    "calibration_end_date",
    "collection_date",
    "forecast_id",
    "trip_id",
    "vehicle_id",
    "stop_id",
    "stop_name",
    "forecast_horizon",
    "arrival_residual_min",
    "journey_cluster",
    "source_file",
    "imported_at_utc",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import bus arrival residuals into SQLite."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--model-version", default="T410_HGBR_DELAY_V1")
    parser.add_argument("--calibration-version", default=CALIBRATION_VERSION)
    parser.add_argument("--calibration-start", default=None)
    parser.add_argument("--calibration-end", default=None)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--save", action="store_true")
    return parser.parse_args()


def load_residual_rows(
    input_path: Path,
    calibration_start: str | None,
    calibration_end: str | None,
) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Arrival residual evaluation data not found: {input_path}\n"
            "Generate the rolling-origin evaluation data before running this process."
        )

    data = pd.read_csv(input_path, low_memory=False)

    required = {
        "forecast_id",
        "collection_date",
        "trip_id",
        "vehicle_id",
        "forecast_horizon",
        "stop_id",
        "stop_name",
        "predicted_arrival",
        "actual_arrival",
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(
            f"Rolling-origin evaluation CSV is missing columns: {missing}"
        )

    data["collection_date"] = pd.to_datetime(
        data["collection_date"], errors="coerce"
    ).dt.date

    data["predicted_arrival"] = pd.to_datetime(
        data["predicted_arrival"], errors="coerce"
    )
    data["actual_arrival"] = pd.to_datetime(
        data["actual_arrival"], errors="coerce"
    )
    data["forecast_horizon"] = pd.to_numeric(
        data["forecast_horizon"], errors="coerce"
    )

    # Recalculate from timestamps to preserve the established residual sign convention.
    data["arrival_residual_min"] = (
        data["actual_arrival"] - data["predicted_arrival"]
    ).dt.total_seconds() / 60.0

    data = data.dropna(
        subset=[
            "forecast_id",
            "collection_date",
            "trip_id",
            "vehicle_id",
            "forecast_horizon",
            "stop_id",
            "arrival_residual_min",
        ]
    ).copy()

    data["forecast_horizon"] = data["forecast_horizon"].astype(int)
    data = data[data["forecast_horizon"] >= 1].copy()

    if calibration_start:
        start = pd.to_datetime(calibration_start).date()
        data = data[data["collection_date"] >= start]
    if calibration_end:
        end = pd.to_datetime(calibration_end).date()
        data = data[data["collection_date"] <= end]

    if data.empty:
        raise ValueError(
            "No valid matched residual rows remain after date filtering."
        )

    # The journey identity: collection_date + trip_id + vehicle_id.
    data["journey_cluster"] = (
        data["collection_date"].astype(str)
        + "|"
        + data["trip_id"].astype(str)
        + "|"
        + data["vehicle_id"].astype(str)
    )

    data["stop_name"] = data["stop_name"].where(
        data["stop_name"].notna(), None
    )

    return data


def inspect_table(connection: sqlite3.Connection) -> None:
    table_exists = connection.execute(
        """
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table'
          AND name = 'forecast_residual_calibration'
        """
    ).fetchone()

    if not table_exists:
        raise RuntimeError(
            "Table forecast_residual_calibration does not exist. "
            "The script will not create or alter your database schema."
        )

    columns = {
        row[1]
        for row in connection.execute(
            "PRAGMA table_info(forecast_residual_calibration)"
        ).fetchall()
    }
    missing = REQUIRED_TABLE_COLUMNS - columns
    if missing:
        raise RuntimeError(
            "forecast_residual_calibration has an unexpected schema. "
            f"Missing columns: {sorted(missing)}"
        )


def main() -> None:
    args = parse_args()

    if not args.db.exists():
        raise FileNotFoundError(f"Database not found: {args.db}")

    rows = load_residual_rows(
        args.input,
        args.calibration_start,
        args.calibration_end,
    )

    calibration_start = str(rows["collection_date"].min())
    calibration_end = str(rows["collection_date"].max())
    imported_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    print("T410 residual calibration prepared.")
    print(f"Input file          : {args.input}")
    print(f"Database            : {args.db}")
    print(f"Calibration version : {args.calibration_version}")
    print(f"Model version       : {args.model_version}")
    print(f"Calibration dates   : {calibration_start} to {calibration_end}")
    print(f"Matched residuals   : {len(rows)}")
    print(f"Journey clusters    : {rows['journey_cluster'].nunique()}")
    print(f"Forecast horizons   : {rows['forecast_horizon'].nunique()}")

    summary = (
        rows.groupby("forecast_horizon")["arrival_residual_min"]
        .agg(
            residual_count="count",
            residual_mean_min="mean",
            residual_sd_min="std",
            residual_q05_min=lambda x: x.quantile(0.05),
            residual_q50_min=lambda x: x.quantile(0.50),
            residual_q90_min=lambda x: x.quantile(0.90),
            residual_q95_min=lambda x: x.quantile(0.95),
        )
        .reset_index()
        .sort_values("forecast_horizon")
    )
    print("\nResidual summary by horizon:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(
        "\nResidual definition: actual_arrival - predicted_arrival "
        "(positive = bus arrived later than predicted)."
    )

    if not args.calibration_start or not args.calibration_end:
        print(
            "\nWARNING: A full-period import is exploratory. "
            "For independent probability evaluation, use an earlier "
            "calibration date window and evaluate risk on later dates."
        )

    if args.dry_run:
        print("\nDRY RUN: database was not modified. Use --save to import.")
        return

    connection = sqlite3.connect(args.db)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        inspect_table(connection)

        # Idempotent replacement of this calibration version only.
        connection.execute(
            """
            DELETE FROM forecast_residual_calibration
            WHERE calibration_version = ?
            """,
            (args.calibration_version,),
        )

        insert_sql = """
            INSERT INTO forecast_residual_calibration (
                calibration_version,
                model_version,
                calibration_start_date,
                calibration_end_date,
                collection_date,
                forecast_id,
                trip_id,
                vehicle_id,
                stop_id,
                stop_name,
                forecast_horizon,
                arrival_residual_min,
                journey_cluster,
                source_file,
                imported_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        records = []
        for row in rows.itertuples(index=False):
            records.append(
                (
                    args.calibration_version,
                    args.model_version,
                    calibration_start,
                    calibration_end,
                    str(row.collection_date),
                    str(row.forecast_id),
                    str(row.trip_id),
                    str(row.vehicle_id),
                    str(row.stop_id),
                    None if pd.isna(row.stop_name) else str(row.stop_name),
                    int(row.forecast_horizon),
                    float(row.arrival_residual_min),
                    str(row.journey_cluster),
                    args.input.name,
                    imported_at,
                )
            )

        connection.executemany(insert_sql, records)
        connection.commit()

        saved_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM forecast_residual_calibration
            WHERE calibration_version = ?
            """,
            (args.calibration_version,),
        ).fetchone()[0]

        violations = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        if saved_count != len(records):
            raise RuntimeError(
                f"Inserted row count mismatch: expected {len(records)}, "
                f"found {saved_count}."
            )
        if violations:
            raise RuntimeError(
                f"Foreign-key violations detected: {violations[:5]}"
            )

        print("\nRESIDUAL CALIBRATION SAVED")
        print(f"Rows saved          : {saved_count}")
        print(f"Calibration version : {args.calibration_version}")
        print(f"Foreign-key check   : {len(violations)} violations")

    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


if __name__ == "__main__":
    main()
