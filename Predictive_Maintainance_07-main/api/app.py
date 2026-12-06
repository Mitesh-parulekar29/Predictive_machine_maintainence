
from flask import Flask, request, jsonify
from flask_cors import CORS

import joblib
import pandas as pd

from pathlib import Path

app = Flask(__name__)
CORS(app)

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# Load models once when API starts
xgb_model = joblib.load(MODELS_DIR / "xgboost_model.pkl")
isolation_model = joblib.load(
    MODELS_DIR / "isolation_forest_model.pkl"
)
preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Predictive Maintenance ML API is running"
    })


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        required_fields = [
            "Type",
            "Air temperature",
            "Process temperature",
            "Rotational speed",
            "Torque",
            "Tool wear"
        ]

        if not isinstance(data, dict):
            return jsonify({"error": "JSON object required"}), 400

        missing = [
            field for field in required_fields
            if field not in data
        ]

        if missing:
            return jsonify({
                "error": "Missing required fields",
                "fields": missing
            }), 400

        machine_data = pd.DataFrame([{
            field: data[field] for field in required_fields
        }])

        # Validate and transform input
        processed_data = preprocessor.transform(machine_data)

        # XGBoost prediction
        failure_probability = float(
            xgb_model.predict_proba(processed_data)[0][1]
        )

        # Isolation Forest prediction
        anomaly_result = isolation_model.predict(processed_data)[0]
        is_anomaly = bool(anomaly_result == -1)

        # Risk classification
        if failure_probability >= 0.70:
            risk = "HIGH"
        elif failure_probability >= 0.30:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        # Recommendation
        if risk == "HIGH":
            recommendation = "Inspect machine immediately"
        elif risk == "MEDIUM" or is_anomaly:
            recommendation = "Schedule machine inspection"
        else:
            recommendation = "Continue normal monitoring"

        return jsonify({
            "success": True,
            "failure_probability": round(
                failure_probability * 100, 2
            ),
            "anomaly_detected": is_anomaly,
            "maintenance_risk": risk,
            "recommendation": recommendation
        })

    except (TypeError, ValueError) as error:
        return jsonify({
            "error": f"Invalid input: {str(error)}"
        }), 400

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({
            "error": "Prediction could not be completed"
        }), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)
