"""Flask REST API for predictive maintenance inference."""

import sys
from pathlib import Path

import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_config import MODELS_DIR, assess_machine_risk, load_model_config
from src.validation import InputValidationError, validate_machine_dataframe

app = Flask(__name__)
CORS(app)

# Load trained artifacts once at startup
xgb_model = joblib.load(MODELS_DIR / "xgboost_model.pkl")
isolation_model = joblib.load(MODELS_DIR / "isolation_forest_model.pkl")
preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
model_config = load_model_config()


@app.route("/", methods=["GET"])
def home():
    """Health check endpoint."""
    return jsonify({"message": "Predictive Maintenance ML API is running"})


@app.route("/predict", methods=["POST"])
def predict():
    """Validate sensor payload and return XGBoost failure risk plus anomaly signal."""
    try:
        data = request.get_json(silent=True)
        machine_data = validate_machine_dataframe(data)
        processed_data = preprocessor.transform(machine_data)

        failure_probability = float(xgb_model.predict_proba(processed_data)[0][1])

        # Isolation Forest acts as a secondary anomaly signal, not a failure classifier.
        anomaly_result = isolation_model.predict(processed_data)[0]
        is_anomaly = bool(anomaly_result == -1)

        assessment = assess_machine_risk(
            failure_probability=failure_probability,
            is_anomaly=is_anomaly,
            config=model_config,
        )

        return jsonify(
            {
                "success": True,
                "failure_probability": round(failure_probability * 100.0, 2),
                "anomaly_detected": is_anomaly,
                **assessment,
            }
        )

    except InputValidationError as error:
        payload: dict[str, object] = {"error": str(error)}
        if error.missing_fields is not None:
            payload["fields"] = error.missing_fields
        return jsonify(payload), 400

    except (TypeError, ValueError) as error:
        return jsonify({"error": f"Invalid input: {str(error)}"}), 400

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction could not be completed"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)
