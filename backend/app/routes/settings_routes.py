"""HTTP routes for user settings endpoints."""
from flask import Blueprint

from app.controllers import settings_controller
from app.services.user_service import active_user_required

settings_bp = Blueprint("settings", __name__, url_prefix="/api/settings")


@settings_bp.route("", methods=["GET"])
@active_user_required
def get_settings():
    return settings_controller.get_settings()


@settings_bp.route("", methods=["PUT"])
@active_user_required
def update_settings():
    return settings_controller.update_settings()
