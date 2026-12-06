"""HTTP routes for reporting endpoints."""
from flask import Blueprint

from app.controllers import report_controller
from app.services.user_service import active_user_required

report_bp = Blueprint("reports", __name__, url_prefix="/api/reports")


@report_bp.route("/summary", methods=["GET"])
@active_user_required
def report_summary():
    return report_controller.get_summary()


@report_bp.route("/export", methods=["GET"])
@active_user_required
def export_report():
    return report_controller.export_report()
