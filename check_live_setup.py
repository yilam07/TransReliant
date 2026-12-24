"""Read-only preflight for the TransReliant live T410 deployment."""
from __future__ import annotations
import os, sqlite3, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from config.settings import DB_PATH

errors, warnings = [], []
print("TRANSRELIANT LIVE SYSTEM PREFLIGHT")
print("Project root:", ROOT)
print("Python:", sys.executable)
print("Python version:", sys.version.split()[0])
print("Database:", DB_PATH)

try:
    import sklearn
    print("scikit-learn:", sklearn.__version__)
    if sklearn.__version__ != "1.7.2":
        errors.append(f"Model runtime requires scikit-learn 1.7.2; found {sklearn.__version__}. Run: py -m pip install scikit-learn==1.7.2")
except Exception as exc:
    errors.append(f"Cannot import scikit-learn: {exc}")

model = ROOT / "data/models/t410_next_stop_histgradientboosting_final.joblib"
print("Model artifact:", "FOUND" if model.is_file() else "MISSING", model)
if not model.is_file(): errors.append("Trained model artifact is missing.")

if not DB_PATH.is_file():
    errors.append("SQLite database is missing.")
else:
    try:
        with sqlite3.connect(DB_PATH, timeout=15) as conn:
            checks = {
                "static T410 route 30000040": "SELECT COUNT(*) FROM static_routes WHERE route_id='30000040'",
                "realtime T410 observations": "SELECT COUNT(*) FROM vehicle_observations WHERE route_id='T410'",
                "operational matched rows": "SELECT COUNT(*) FROM operational_stop_observations",
                "residual calibration rows": "SELECT COUNT(*) FROM forecast_residual_calibration",
                "nominal MRT departure rows": "SELECT COUNT(*) FROM rail_departure_opportunities",
                "active walking assumptions": "SELECT COUNT(*) FROM walking_time_config WHERE is_active=1",
                "registered active model": "SELECT COUNT(*) FROM model_versions WHERE model_version='T410_HGBR_DELAY_V1' AND is_active=1",
            }
            for label, sql in checks.items():
                n = conn.execute(sql).fetchone()[0]
                print(f"{label}: {n:,}")
                if label == "static T410 route 30000040" and n == 0: errors.append("No imported T410 static feed (route_id 30000040). Run static_downloader.py.")
                if label == "realtime T410 observations" and n == 0: warnings.append("No raw T410 realtime observations yet; confirm feed connectivity/route filter.")
                if label == "operational matched rows" and n == 0: warnings.append("No operational stop matches yet; live matcher must process new observations.")
                if label == "residual calibration rows" and n == 0: warnings.append("No empirical residual calibration; transfer-risk probabilities will be unavailable.")
                if label == "nominal MRT departure rows" and n == 0: warnings.append("No nominal train departures; transfer-risk calculation cannot produce scenarios.")
                if label == "active walking assumptions" and n < 2: warnings.append("Pintu A/Pintu B walking assumptions are incomplete; calculator will report its existing validation error.")
                if label == "registered active model" and n == 0: errors.append("Existing T410 model version is not registered as active in model_versions.")
            latest_static = conn.execute("SELECT MAX(downloaded_at_utc) FROM static_feed_versions").fetchone()[0]
            latest_obs = conn.execute("SELECT MAX(collected_at_utc) FROM vehicle_observations WHERE route_id='T410'").fetchone()[0]
            latest_match = conn.execute("SELECT MAX(gps_time_local) FROM operational_stop_observations").fetchone()[0]
            print("Latest static download (UTC):", latest_static)
            print("Latest raw GPS collection (UTC):", latest_obs)
            print("Latest matched GPS time (local):", latest_match)
    except Exception as exc:
        errors.append(f"Database validation failed: {exc}")

for msg in warnings: print("WARNING:", msg)
for msg in errors: print("ERROR:", msg)
if errors:
    print(f"PREFLIGHT FAILED ({len(errors)} error(s)). Fix errors before starting the live service.")
    raise SystemExit(1)
print("PREFLIGHT PASSED. Warnings, if any, describe unavailable live data or optional coverage.")
