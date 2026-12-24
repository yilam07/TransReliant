from __future__ import annotations

import argparse
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import sklearn

# When this file is executed directly, Python places src/prediction/ rather
# than the project root on sys.path. Add the project root so config.settings
# can be imported reliably from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from config.settings import MODEL_DIR
except ModuleNotFoundError as exc:  # pragma: no cover - depends on project layout
    raise ModuleNotFoundError(
        f"Could not import config.settings from project root: {PROJECT_ROOT}. "
        "Check that config/settings.py exists."
    ) from exc


MODEL_FILENAME = "t410_next_stop_histgradientboosting_final.joblib"
MODEL_PATH = MODEL_DIR / MODEL_FILENAME
TRAINED_SCIKIT_LEARN_VERSION = "1.7.2"
TARGET_NAME = "target_delay_min"

EXPECTED_FEATURES = [
    "current_latitude",
    "current_longitude",
    "vehicle_speed",
    "bearing_sin",
    "bearing_cos",
    "current_stop_sequence",
    "scheduled_travel_time_to_next_min",
    "current_stop_delay_min",
    "hour",
    "day_of_week",
    "is_weekend",
    "peak_hour",
    "public_holiday",
    "school_holiday",
    "rainfall",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "weather_category",
]


@dataclass(frozen=True)
class LoadedModel:
    model: Any
    features: tuple[str, ...]
    target: str
    model_name: str
    artifact_path: Path
    sklearn_version: str


def load_model(
    model_path: str | Path | None = None,
    *,
    require_matching_sklearn_version: bool = True,
) -> LoadedModel:
    path = Path(model_path) if model_path is not None else MODEL_PATH
    path = path.expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {path}\n"
            "Expected it at data/models/" + MODEL_FILENAME
        )

    if require_matching_sklearn_version and sklearn.__version__ != TRAINED_SCIKIT_LEARN_VERSION:
        raise RuntimeError(
            "scikit-learn version mismatch. The saved model was trained/serialized "
            f"with scikit-learn {TRAINED_SCIKIT_LEARN_VERSION}, but this Python "
            f"environment has {sklearn.__version__}. Install the matching version "
            "using the same Python interpreter that runs this project:\n"
            "python -m pip install scikit-learn==1.7.2"
        )
    elif sklearn.__version__ != TRAINED_SCIKIT_LEARN_VERSION:
        warnings.warn(
            f"Loading an artifact saved with scikit-learn "
            f"{TRAINED_SCIKIT_LEARN_VERSION} under {sklearn.__version__}. "
            "This is for inspection/testing only; compatibility is not guaranteed.",
            RuntimeWarning,
            stacklevel=2,
        )

    artifact = joblib.load(path)
    if not isinstance(artifact, dict):
        raise TypeError(
            "Unexpected model artifact format: expected a dictionary containing "
            "'model', 'features', 'target' and 'model_name'."
        )

    required_keys = {"model", "features"}
    missing_keys = required_keys.difference(artifact)
    if missing_keys:
        raise ValueError(f"Model artifact is missing required keys: {sorted(missing_keys)}")

    model = artifact["model"]
    if not callable(getattr(model, "predict", None)):
        raise TypeError("The saved 'model' object does not provide a callable predict() method.")

    features = tuple(artifact["features"])
    if list(features) != EXPECTED_FEATURES:
        raise ValueError(
            "The saved model's feature schema does not match the established 20-feature "
            "training schema.\n"
            f"Saved features ({len(features)}): {list(features)}\n"
            f"Expected features ({len(EXPECTED_FEATURES)}): {EXPECTED_FEATURES}"
        )

    target = artifact.get("target", TARGET_NAME)
    if target != TARGET_NAME:
        raise ValueError(
            f"Unexpected model target: {target!r}; expected {TARGET_NAME!r}."
        )

    return LoadedModel(
        model=model,
        features=features,
        target=target,
        model_name=str(artifact.get("model_name", "Unknown")),
        artifact_path=path,
        sklearn_version=sklearn.__version__,
    )


def print_model_info(bundle: LoadedModel) -> None:
    print("T410 trained model loaded successfully.")
    print(f"Model name       : {bundle.model_name}")
    print(f"Artifact         : {bundle.artifact_path}")
    print(f"Estimator        : {type(bundle.model).__name__}")
    print(f"scikit-learn     : {bundle.sklearn_version}")
    print(f"Target           : {bundle.target}")
    print(f"Feature count    : {len(bundle.features)}")
    print("Feature schema   : VALID")
    for index, feature in enumerate(bundle.features, start=1):
        print(f"  {index:02d}. {feature}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Load and validate the trained T410 delay model.")
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional explicit path to the .joblib artifact.",
    )
    args = parser.parse_args()

    loaded = load_model(args.model_path)
    print_model_info(loaded)


if __name__ == "__main__":
    main()
