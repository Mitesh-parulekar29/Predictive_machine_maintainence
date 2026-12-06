"""Request handlers for dashboard endpoint."""
from flask import jsonify

from app.services.dashboard_service import get_dashboard_data


def get_dashboard():
    """Return aggregated machine health counts and recent activity."""
    return jsonify(get_dashboard_data()), 200
