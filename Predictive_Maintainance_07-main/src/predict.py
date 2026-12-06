"""CLI inference script using shared validation and cost-tuned thresholds."""

import sys
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_config import MODELS_DIR, assess_machine_risk, load_model_config
from src.validation import validate_machine_dataframe


def predict_sample(sample_payload: dict[str, object] | None = None) -> dict[str, object]:
    """Run validated prediction on a single machine payload."""
    if sample_payload is None:
        sample_payload = {
            "Type": "M",
            "Air temperature": 300.5,
            "Process temperature": 310.5,
            "Rotational speed": 1500,
            "Torque": 45.0,
            "Tool wear": 120,
        }

    xgb_model = joblib.load(MODELS_DIR / "xgboost_model.pkl")
    isolation_model = joblib.load(MODELS_DIR / "isolation_forest_model.pkl")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
    model_config = load_model_config()

    machine_data = validate_machine_dataframe(sample_payload)
    processed_data = preprocessor.transform(machine_data)

    failure_probability = float(xgb_model.predict_proba(processed_data)[0][1])
    is_anomaly = bool(isolation_model.predict(processed_data)[0] == -1)

    assessment = assess_machine_risk(
        failure_probability=failure_probability,
        is_anomaly=is_anomaly,
        config=model_config,
    )
    return {
        "machine_type": str(machine_data.iloc[0]["Type"]),
        "failure_probability_pct": round(failure_probability * 100.0, 2),
        "anomaly_detected": is_anomaly,
        **assessment,
    }


if __name__ == "__main__":
    result = predict_sample()
    print("\n MACHINE HEALTH REPORT ")
    print("Machine Type:", result["machine_type"])
    print("Failure Probability:", result["failure_probability_pct"], "%")
    print("Predicted Failure:", result["predicted_failure"])
    print("Anomaly Detected (Secondary):", result["anomaly_detected"])
    print("Maintenance Risk:", result["maintenance_risk"])
    print("Recommendation:", result["recommendation"])
