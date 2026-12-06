"""Shared model configuration, paths, and risk assessment helpers."""

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_CONFIG_PATH = MODELS_DIR / "model_config.json"

DEFAULT_MODEL_CONFIG: dict[str, Any] = {
    "failure_threshold": 0.10,
    "high_risk_threshold": 0.35,
    "fn_cost": 10.0,
    "fp_cost": 1.0,
}


def load_model_config(path: Path = MODEL_CONFIG_PATH) -> dict[str, Any]:
    """Load persisted threshold/model metadata, falling back to safe defaults."""
    if not path.exists():
        return dict(DEFAULT_MODEL_CONFIG)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    merged = dict(DEFAULT_MODEL_CONFIG)
    merged.update(data)
    return merged


def save_model_config(config: dict[str, Any], path: Path = MODEL_CONFIG_PATH) -> None:
    """Persist model thresholds and evaluation summary as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)


def assess_machine_risk(
    failure_probability: float,
    is_anomaly: bool,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Derive binary failure prediction, risk tier, and maintenance recommendation.

    Isolation Forest is treated strictly as a secondary anomaly signal that upgrades
    otherwise-LOW risk readings to a scheduled inspection rather than classifying failure.
    """
    failure_threshold = float(config["failure_threshold"])
    high_risk_threshold = max(float(config["high_risk_threshold"]), failure_threshold)

    predicted_failure = bool(failure_probability >= failure_threshold)

    if failure_probability >= high_risk_threshold:
        risk = "HIGH"
        recommendation = "Inspect machine immediately"
    elif failure_probability >= failure_threshold:
        risk = "MEDIUM"
        recommendation = "Schedule machine inspection"
    else:
        risk = "LOW"
        recommendation = (
            "Schedule machine inspection"
            if is_anomaly
            else "Continue normal monitoring"
        )

    return {
        "predicted_failure": predicted_failure,
        "maintenance_risk": risk,
        "recommendation": recommendation,
        "secondary_anomaly_signal": bool(is_anomaly),
    }
