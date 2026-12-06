"""HTTP routes for dashboard endpoint."""
from flask import Blueprint

from app.controllers import dashboard_controller
from app.services.user_service import active_user_required

dashboard_bp = Blueprint("dashboard", __name__, url_prefix="/api/dashboard")


@dashboard_bp.route("", methods=["GET"])
@active_user_required
def dashboard():
    return dashboard_controller.get_dashboard()
