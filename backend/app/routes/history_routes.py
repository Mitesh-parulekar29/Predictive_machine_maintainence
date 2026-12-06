"""HTTP routes for prediction history endpoints."""
from flask import Blueprint

from app.controllers import history_controller
from app.services.user_service import active_user_required

history_bp = Blueprint("history", __name__, url_prefix="/api/history")


@history_bp.route("", methods=["GET"])
@active_user_required
def get_history():
    return history_controller.list_history()


@history_bp.route("/<prediction_id>", methods=["GET"])
@active_user_required
def get_history_detail(prediction_id):
    return history_controller.get_history_detail(prediction_id)
