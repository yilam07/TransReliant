# Central project paths for the T410 Adaptive Transit Connector
from pathlib import Path

# This file lives in <project_root>/config/settings.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "transit_reliant.db"

MODEL_DIR = DATA_DIR / "models"
PROCESSED_DIR = DATA_DIR / "processed"

ARCHIVE_DIR = PROJECT_ROOT / "archive"
STATIC_ARCHIVE_DIR = ARCHIVE_DIR / "static_gtfs"
VEHICLE_ARCHIVE_DIR = ARCHIVE_DIR / "vehicle_positions"

LOG_DIR = PROJECT_ROOT / "logs"

# Create directories only. This does not create, overwrite, or reset the DB
for directory in (
    DATA_DIR, MODEL_DIR, PROCESSED_DIR,
    STATIC_ARCHIVE_DIR, VEHICLE_ARCHIVE_DIR, LOG_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)
