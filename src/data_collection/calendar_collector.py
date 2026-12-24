from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import date
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from config.settings import DB_PATH  # type: ignore
except Exception:
    # Fallback matches the default path documented by database.py.
    DB_PATH = PROJECT_ROOT / "data" / "transit_reliant.db"

API_URL = "https://malaysia-holiday.dydxsoft.my/api/v1/holidays"
API_STATES = ("KUL", "SGR")
API_SOURCE = "Malaysia Holiday API"

# Official KPM Group B dates (Selangor + Wilayah Persekutuan Kuala Lumpur).
# Each entry is inclusive. The source/version strings identify the KPM circular.
KPM_SCHOOL_HOLIDAYS: dict[int, dict[str, Any]] = {
    2026: {
        "source": "Kementerian Pendidikan Malaysia (KPM)",
        "source_version": "Surat Siaran KPM Bil. 3 Tahun 2025 - Kalendar Akademik 2026",
        "periods": [
            ("2026-02-16", "2026-02-20", "Cuti tambahan Tahun Baru Cina (Kumpulan B)"),
            ("2026-03-19", "2026-03-20", "Cuti tambahan Hari Raya Aidilfitri (Kumpulan B)"),
            ("2026-03-21", "2026-03-29", "Cuti Penggal 1 Tahun 2026 (Kumpulan B)"),
            ("2026-05-23", "2026-06-07", "Cuti Pertengahan Tahun 2026 (Kumpulan B)"),
            ("2026-08-29", "2026-09-06", "Cuti Penggal 2 Tahun 2026 (Kumpulan B)"),
            ("2026-11-10", "2026-11-10", "Cuti tambahan Deepavali (Kumpulan B, kecuali Sarawak)"),
            ("2026-12-05", "2026-12-31", "Cuti Akhir Persekolahan Tahun 2026 (Kumpulan B)"),
        ],
    },
    2027: {
        "source": "Kementerian Pendidikan Malaysia (KPM)",
        "source_version": "Surat Siaran KPM Bil. 1 Tahun 2026 - Kalendar Akademik 2027",
        "periods": [
            ("2027-02-05", "2027-02-05", "Cuti tambahan Tahun Baru Cina (Kumpulan B)"),
            ("2027-02-09", "2027-02-12", "Cuti tambahan Tahun Baru Cina (Kumpulan B)"),
            ("2027-03-06", "2027-03-14", "Cuti Penggal 1 Tahun 2027 (Kumpulan B)"),
            ("2027-05-18", "2027-05-19", "Cuti tambahan Hari Raya Korban (Kumpulan B)"),
            ("2027-05-21", "2027-05-21", "Cuti tambahan Hari Wesak (Kumpulan B)"),
            ("2027-05-22", "2027-06-06", "Cuti Pertengahan Tahun 2027 (Kumpulan B)"),
            ("2027-08-28", "2027-09-05", "Cuti Penggal 2 Tahun 2027 (Kumpulan B)"),
            ("2027-10-27", "2027-10-29", "Cuti tambahan Deepavali (Kumpulan B, kecuali Sarawak)"),
            ("2027-12-04", "2027-12-31", "Cuti Akhir Persekolahan Tahun 2027 (Kumpulan B)"),
        ],
    },
}

REQUIRED_COLUMNS = {
    "calendar_type", "start_date", "end_date", "is_holiday",
    "description", "source", "source_version",
}


def _fetch_public_holidays(year: int, session: requests.Session) -> list[dict[str, Any]]:
    """Fetch published holidays for KL and Selangor and validate the API payload."""
    records: list[dict[str, Any]] = []
    for state in API_STATES:
        response = session.get(
            API_URL,
            params={"year": year, "state": state, "include_source": 1},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()

        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise ValueError(
                f"Unexpected API response for {state}/{year}: expected an object "
                "containing a 'data' list."
            )

        meta = payload.get("meta", {})
        returned_year = meta.get("year", year) if isinstance(meta, dict) else year
        returned_state = meta.get("state", state) if isinstance(meta, dict) else state
        if int(returned_year) != year or returned_state != state:
            raise ValueError(
                f"API response mismatch: requested {state}/{year}, "
                f"received {returned_state}/{returned_year}."
            )

        for item in payload["data"]:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid holiday record returned for {state}/{year}.")
            holiday_date = item.get("date")
            name = item.get("name")
            if not holiday_date or not name:
                raise ValueError(f"Holiday record missing date/name: {item!r}")

            # Validate dates and prevent out-of-year or malformed API records.
            parsed = date.fromisoformat(str(holiday_date))
            if parsed.year != year:
                raise ValueError(
                    f"API returned out-of-year holiday {holiday_date!r} for {year}."
                )

            source_info = item.get("source") or {}
            source_name = (
                source_info.get("source_name")
                if isinstance(source_info, dict)
                else None
            )
            source_version = (
                f"{year}; API source: {source_name}"
                if source_name
                else f"{year}; Malaysia Holiday API"
            )

            records.append({
                "calendar_type": "public_holiday",
                "start_date": parsed.isoformat(),
                "end_date": parsed.isoformat(),
                "is_holiday": 1,
                "description": str(name).strip(),
                "source": f"{API_SOURCE} ({state})",
                "source_version": source_version,
            })

    # Same federal holiday may be returned for both KUL and SGR.
    # Keep one row when date + name match; retain both if names differ.
    deduped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in records:
        key = (row["start_date"], row["description"])
        if key not in deduped:
            deduped[key] = row
        else:
            existing = deduped[key]
            existing["source"] = f"{API_SOURCE} (KUL + SGR)"
    return list(deduped.values())


def _build_rows(year: int, session: requests.Session) -> list[dict[str, Any]]:
    rows = _fetch_public_holidays(year, session)

    # Coverage rows let downstream code distinguish "known non-holiday"
    # from "calendar data not yet available for this date/year".
    rows.append({
        "calendar_type": "public_holiday_coverage",
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "is_holiday": 0,
        "description": f"Public-holiday API coverage for {year} (KUL + SGR)",
        "source": API_SOURCE,
        "source_version": f"{year}; API coverage retrieved during import",
    })

    school = KPM_SCHOOL_HOLIDAYS.get(year)
    if school:
        rows.append({
            "calendar_type": "school_holiday_coverage",
            "start_date": f"{year}-01-01",
            "end_date": f"{year}-12-31",
            "is_holiday": 0,
            "description": f"KPM Group B school-calendar coverage for {year}",
            "source": school["source"],
            "source_version": school["source_version"],
        })
        for start, end, description in school["periods"]:
            # Guard against accidental dates outside the requested year.
            if date.fromisoformat(start).year != year or date.fromisoformat(end).year != year:
                raise ValueError(f"School-holiday period falls outside {year}: {start}–{end}")
            rows.append({
                "calendar_type": "school_holiday",
                "start_date": start,
                "end_date": end,
                "is_holiday": 1,
                "description": description,
                "source": school["source"],
                "source_version": school["source_version"],
            })
    else:
        print(
            f"WARNING: No official KPM Group B school-calendar mapping is configured "
            f"for {year}; school-holiday coverage will remain unknown for that year."
        )

    return rows


def import_calendar(
    db_path: Path,
    start_year: int,
    end_year: int,
) -> dict[str, Any]:
    if start_year > end_year:
        raise ValueError("--start-year must be less than or equal to --end-year")
    if start_year < 2000 or end_year > 2100:
        raise ValueError("Years must be between 2000 and 2100.")
    if not db_path.exists():
        raise FileNotFoundError(
            f"Database not found: {db_path}. Start your project once to initialise it."
        )

    conn = sqlite3.connect(db_path, timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        table = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='calendar_reference'"
        ).fetchone()
        if not table:
            raise RuntimeError("calendar_reference table does not exist in this database.")

        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(calendar_reference)")
        }
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise RuntimeError(f"calendar_reference is missing columns: {sorted(missing)}")

        all_rows: list[dict[str, Any]] = []
        with requests.Session() as session:
            session.headers.update({"User-Agent": "T410-Calendar-Importer/1.0"})
            for year in range(start_year, end_year + 1):
                year_rows = _build_rows(year, session)
                print(f"{year}: fetched {sum(r['calendar_type'] == 'public_holiday' for r in year_rows)} public holidays; "
                      f"{sum(r['calendar_type'] == 'school_holiday' for r in year_rows)} KPM school-holiday periods.")
                all_rows.extend(year_rows)

        sql = """
            INSERT INTO calendar_reference
                (calendar_type, start_date, end_date, is_holiday,
                 description, source, source_version)
            VALUES
                (:calendar_type, :start_date, :end_date, :is_holiday,
                 :description, :source, :source_version)
            ON CONFLICT(calendar_type, start_date, end_date, description)
            DO UPDATE SET
                is_holiday = excluded.is_holiday,
                source = excluded.source,
                source_version = excluded.source_version
        """
        with conn:
            # Clean up the earlier erroneous 2027 CNY continuous interval
            # (KPM Group B does not list 8 February 2027 as an extra school holiday).
            conn.execute(
                """DELETE FROM calendar_reference
                   WHERE calendar_type = 'school_holiday'
                     AND start_date = '2027-02-05'
                     AND end_date = '2027-02-12'
                     AND description = 'Cuti tambahan Tahun Baru Cina (Kumpulan B)'"""
            )
            conn.executemany(sql, all_rows)

        summary = conn.execute(
            """
            SELECT calendar_type, COUNT(*) AS records,
                   MIN(start_date) AS first_date, MAX(end_date) AS last_date
            FROM calendar_reference
            WHERE end_date >= ? AND start_date <= ?
            GROUP BY calendar_type
            ORDER BY calendar_type
            """,
            (f"{start_year}-01-01", f"{end_year}-12-31"),
        ).fetchall()

        return {
            "database": str(db_path),
            "years": [start_year, end_year],
            "rows_processed": len(all_rows),
            "summary": [
                {
                    "calendar_type": row[0],
                    "records": row[1],
                    "first_date": row[2],
                    "last_date": row[3],
                }
                for row in summary
            ],
        }
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(DB_PATH), help="SQLite database path")
    parser.add_argument("--start-year", type=int, required=True)
    parser.add_argument("--end-year", type=int, required=True)
    args = parser.parse_args()

    report = import_calendar(args.db, args.start_year, args.end_year)
    print("\nCalendar import completed.")
    for key, value in report.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
