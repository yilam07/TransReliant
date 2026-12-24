from __future__ import annotations

import csv
import json
import logging
import os
import signal
import time
import uuid

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys

# Resolve project root so this script works from any current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests

from google.protobuf.json_format import MessageToDict
from google.transit import gtfs_realtime_pb2

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from database import TransitDatabase
from config.settings import DB_PATH, LOG_DIR, VEHICLE_ARCHIVE_DIR


# ============================================================
# 1. Configuration
# ============================================================

FEED_URL = os.getenv(
    "GTFS_RT_URL",
    "https://api.data.gov.my/gtfs-realtime/vehicle-position/prasarana"
    "?category=rapid-bus-mrtfeeder",
)

TARGET_ROUTE_ID = "T410"

INTERVAL = max(5, int(os.getenv("COLLECT_INTERVAL", "30")))
TIMEOUT = max(5, int(os.getenv("REQUEST_TIMEOUT", "20")))

# Shared paths are defined in config/settings.py.
# This script never initializes, replaces, or resets the existing database.
VEHICLE_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Logging
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            LOG_DIR / "collector.log",
            encoding="utf-8",
        ),
    ],
)

logger = logging.getLogger("t410_collector")


# ============================================================
# 3. Database
# ============================================================

db = TransitDatabase(db_path=DB_PATH)

stop_requested = False


# ============================================================
# 4. CSV structure
# ============================================================

CSV_FIELDS = [
    "observation_id",
    "run_id",
    "collected_at_utc",
    "feed_timestamp_utc",
    "vehicle_timestamp_utc",
    "entity_id",
    "route_id",
    "trip_id",
    "vehicle_id",
    "vehicle_label",
    "license_plate",
    "current_status",
    "current_stop_sequence",
    "stop_id",
    "latitude",
    "longitude",
    "position_accuracy_m",
    "speed_mps",
    "bearing_deg",
    "odometer_m",
    "congestion_level",
    "occupancy_status",
    "raw_json",
]


# ============================================================
# 5. HTTP session
# ============================================================

def make_session() -> requests.Session:

    session = requests.Session()

    retry = Retry(
        total=3,
        connect=3,
        read=2,
        backoff_factor=1,
        status_forcelist=(
            429,
            500,
            502,
            503,
            504,
        ),
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=True,
    )

    adapter = HTTPAdapter(max_retries=retry)

    session.mount("https://", adapter)
    session.mount("http://", adapter)

    session.headers.update({
        "User-Agent": "T410-Adaptive-Transit-Connector/1.0"
    })

    return session


# ============================================================
# 6. Timestamp conversion
# ============================================================

def iso_utc(unix_seconds):

    if unix_seconds in (None, ""):
        return None

    try:
        return datetime.fromtimestamp(
            int(unix_seconds),
            tz=timezone.utc,
        ).isoformat(timespec="seconds")

    except (TypeError, ValueError, OverflowError):
        return None


# ============================================================
# 7. Extract route ID directly from protobuf
# ============================================================

def get_route_id(vehicle):
    try:
        if not vehicle.HasField("trip"):
            return None

        route_id = vehicle.trip.route_id

        if route_id is None:
            return None

        return str(route_id).strip() or None

    except (AttributeError, ValueError):
        return None


# ============================================================
# 8. Parse vehicle entity
# ============================================================

def parse_entity(entity, collected_at, feed_timestamp):

    vehicle = entity.vehicle

    # Extract route ID directly from protobuf
    route_id = get_route_id(vehicle)

    # Strictly retain T410 only
    if route_id != TARGET_ROUTE_ID:
        return None

    # Convert protobuf vehicle information into dictionary
    v = MessageToDict(
        vehicle,
        preserving_proto_field_name=False,
    )

    trip = v.get("trip") or {}
    pos = v.get("position") or {}
    descriptor = v.get("vehicle") or {}

    entity_id = entity.id or None

    raw_entity = {
        "id": entity_id,
        "vehicle": v,
    }

    row = {
        "collected_at_utc": collected_at,
        "feed_timestamp_utc": feed_timestamp,
        "vehicle_timestamp_utc": iso_utc(v.get("timestamp")),

        "entity_id": entity_id,
        "route_id": route_id,

        "trip_id": (
            trip.get("tripId")
            or trip.get("trip_id")
        ),

        "vehicle_id": descriptor.get("id"),
        "vehicle_label": descriptor.get("label"),
        "license_plate": descriptor.get("licensePlate"),

        "current_status": v.get("currentStatus"),

        "current_stop_sequence": (
            v.get("currentStopSequence")
        ),

        "stop_id": v.get("stopId"),

        "latitude": pos.get("latitude"),
        "longitude": pos.get("longitude"),
        "position_accuracy_m": pos.get("accuracy"),

        "speed_mps": pos.get("speed"),
        "bearing_deg": pos.get("bearing"),
        "odometer_m": pos.get("odometer"),

        "congestion_level": v.get("congestionLevel"),
        "occupancy_status": v.get("occupancyStatus"),

        "raw_json": json.dumps(
            raw_entity,
            ensure_ascii=False,
        ),
    }

    csv_row = dict(row)

    csv_row["vehicle_timestamp_utc"] = iso_utc(
        v.get("timestamp")
    )

    return row, csv_row


# ============================================================
# 9. CSV archive
# ============================================================

def append_csv(date_key, rows):

    if not rows:
        return None

    path = (
        VEHICLE_ARCHIVE_DIR
        / f"t410_vehicle_positions_{date_key}.csv"
    )

    new_file = not path.exists()

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=CSV_FIELDS,
            extrasaction="ignore",
        )

        if new_file:
            writer.writeheader()

        writer.writerows(rows)

    return path


# ============================================================
# 10. Collect one polling cycle
# ============================================================

def collect_once(session):

    now = datetime.now(timezone.utc)

    collected_at = now.isoformat(timespec="seconds")
    date_key = now.strftime("%Y-%m-%d")

    run_id = str(uuid.uuid4())

    db.create_collection_run(
        run_id,
        started_at_utc=collected_at,
        collector_version="1.2.0",
        metadata={
            "feed_url": FEED_URL,
            "target_route_id": TARGET_ROUTE_ID,
        },
    )

    succeeded = 0
    received = 0
    stored = 0
    feed_timestamp = None

    try:

        # ----------------------------------------------------
        # Fetch feed
        # ----------------------------------------------------

        response = session.get(
            FEED_URL,
            timeout=TIMEOUT,
        )

        response.raise_for_status()

        succeeded = 1

        # ----------------------------------------------------
        # Parse protobuf feed
        # ----------------------------------------------------

        feed = gtfs_realtime_pb2.FeedMessage()

        feed.ParseFromString(response.content)

        if feed.header.timestamp:
            feed_timestamp = iso_utc(
                feed.header.timestamp
            )

        received = sum(
            1
            for entity in feed.entity
            if entity.HasField("vehicle")
        )

        # ----------------------------------------------------
        # Inspect route IDs in the live feed
        # ----------------------------------------------------

        route_counts = Counter()
        missing_route = 0

        for entity in feed.entity:

            if not entity.HasField("vehicle"):
                continue

            route_id = get_route_id(entity.vehicle)

            if route_id:
                route_counts[route_id] += 1
            else:
                missing_route += 1

        # ----------------------------------------------------
        # Process T410 vehicles
        # ----------------------------------------------------

        csv_rows = []
        inserted_ids = []

        for entity in feed.entity:

            if not entity.HasField("vehicle"):
                continue

            parsed = parse_entity(
                entity,
                collected_at,
                feed_timestamp,
            )

            if parsed is None:
                continue

            db_row, csv_row = parsed

            db_row["run_id"] = run_id

            observation_id = db.add_vehicle_observation(
                db_row
            )

            csv_row["observation_id"] = observation_id
            csv_row["run_id"] = run_id

            csv_rows.append(csv_row)
            inserted_ids.append(observation_id)

            stored += 1

        # ----------------------------------------------------
        # Save CSV archive
        # ----------------------------------------------------

        archive_path = append_csv(
            date_key,
            csv_rows,
        )

        if archive_path and inserted_ids:

            db.execute(
                """
                UPDATE vehicle_observations
                SET archive_file = ?
                WHERE run_id = ?
                """,
                (
                    str(archive_path),
                    run_id,
                ),
            )

        # ----------------------------------------------------
        # Record successful collection run
        # ----------------------------------------------------

        db.finish_collection_run(
            run_id,
            "completed",
            requests_made=1,
            requests_succeeded=succeeded,
            observations_received=received,
            observations_stored=stored,
            feed_timestamp_utc=feed_timestamp,
        )

        # ----------------------------------------------------
        # Logging
        # ----------------------------------------------------

        logger.info(
            "Feed OK | entities=%d | vehicle entities=%d "
            "| T410 stored=%d",
            len(feed.entity),
            received,
            stored,
        )

        # Log route information only when T410 is absent
        if stored == 0:

            logger.warning(
                "No T410 vehicles found in this polling cycle."
            )

            logger.info(
                "Available route IDs: %s",
                dict(
                    route_counts.most_common()
                ),
            )

            logger.info(
                "Vehicles without route ID: %d",
                missing_route,
            )

        else:

            logger.info(
                "T410 vehicles found: %d",
                stored,
            )

        return stored

    except Exception as exc:

        try:

            db.finish_collection_run(
                run_id,
                "failed",
                requests_made=1,
                requests_succeeded=succeeded,
                observations_received=received,
                observations_stored=stored,
                feed_timestamp_utc=feed_timestamp,
                error_message=str(exc)[:2000],
            )

            db.log_event(
                "ERROR",
                "collector",
                "COLLECTION_FAILED",
                str(exc),
                {
                    "run_id": run_id,
                    "feed_url": FEED_URL,
                },
            )

        except Exception:

            logger.exception(
                "Failed to record collection error"
            )

        raise


# ============================================================
# 11. Graceful shutdown
# ============================================================

def request_shutdown(signum, frame):

    global stop_requested

    stop_requested = True

    logger.info(
        "Shutdown requested; stopping after this cycle."
    )


# ============================================================
# 12. Main execution
# ============================================================

def main():

    signal.signal(
        signal.SIGINT,
        request_shutdown,
    )

    if hasattr(signal, "SIGTERM"):

        signal.signal(
            signal.SIGTERM,
            request_shutdown,
        )

    logger.info("Starting T410 collector")
    logger.info("Collector version: 1.2.0")
    logger.info("Feed URL: %s", FEED_URL)
    logger.info("Target route: %s", TARGET_ROUTE_ID)
    logger.info("Poll interval: %d seconds", INTERVAL)
    logger.info("Database: %s", db.db_path)
    logger.info("CSV archive: %s", VEHICLE_ARCHIVE_DIR)

    session = make_session()

    try:

        while not stop_requested:

            started = time.monotonic()

            try:

                collect_once(session)

            except requests.RequestException as exc:

                logger.error(
                    "Feed request failed: %s",
                    exc,
                )

            except Exception:

                logger.exception(
                    "Collection cycle failed"
                )

            remaining = max(
                0,
                INTERVAL - (
                    time.monotonic() - started
                ),
            )

            if remaining and not stop_requested:
                time.sleep(remaining)

    finally:

        session.close()

        logger.info("Collector stopped.")


if __name__ == "__main__":
    main()
