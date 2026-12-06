"""HTTP routes for root, health, and prediction endpoints."""
from flask import Blueprint

from app.controllers import prediction_controller
from app.services.user_service import active_user_required

prediction_bp = Blueprint("prediction", __name__)


@prediction_bp.route("/", methods=["GET"])
@active_user_required
def home():
    return prediction_controller.home()


@prediction_bp.route("/api/health", methods=["GET"])
def health():
    return prediction_controller.health()


@prediction_bp.route("/predict", methods=["POST"])
@active_user_required
def predict():
    return prediction_controller.predict()
