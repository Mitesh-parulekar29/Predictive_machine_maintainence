"""HTTP routes for alert endpoints."""
from flask import Blueprint

from app.controllers import alert_controller
from app.services.user_service import active_user_required

alert_bp = Blueprint("alerts", __name__, url_prefix="/api/alerts")


@alert_bp.route("", methods=["GET"])
@active_user_required
def list_alerts():
    return alert_controller.get_alerts()


@alert_bp.route("/<alert_id>", methods=["PUT"])
@active_user_required
def update_alert(alert_id):
    return alert_controller.modify_alert(alert_id)
