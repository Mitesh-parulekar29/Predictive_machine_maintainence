"""Request handlers for health and prediction endpoints."""
from flask import current_app, g, jsonify, request

from app.extensions import check_db_health
from app.ml.model_loader import get_model_status
from app.services.prediction_service import run_prediction
from app.utils.helpers import DatabaseUnavailableError
from app.utils.validators import InvalidInput


def home():
    """Return basic API status."""
    return jsonify({"message": "Predictive Maintenance ML API is running"})


def health():
    """Report database and ML model status."""
    db_status = check_db_health()
    model_status = get_model_status()
    overall = "ok" if (db_status["connected"] and model_status["loaded"]) else "degraded"
    status_code = 200 if model_status["loaded"] else 503
    return jsonify({
        "status": overall,
        "api": "running",
        "database": db_status,
        "model": model_status,
    }), status_code


def predict():
    """Validate incoming sensor reading JSON, run screening prediction, and store result."""
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "JSON body required"}), 400

    try:
        user_id = g.current_user["id"] if getattr(g, "current_user", None) else None
        result = run_prediction(data, user_id=user_id)
    except InvalidInput as error:
        return jsonify({"error": "Invalid input", "details": error.errors}), 400
    except DatabaseUnavailableError:
        raise
    except Exception:
        current_app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction could not be completed"}), 500

    return jsonify({"success": True, **result}), 200
