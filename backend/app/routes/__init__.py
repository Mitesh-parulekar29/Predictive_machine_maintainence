"""Blueprint registration for all API routes."""
from flask import Flask

from app.routes.alert_routes import alert_bp
from app.routes.auth_routes import auth_bp
from app.routes.dashboard_routes import dashboard_bp
from app.routes.history_routes import history_bp
from app.routes.machine_routes import machine_bp
from app.routes.prediction_routes import prediction_bp
from app.routes.report_routes import report_bp
from app.routes.settings_routes import settings_bp
from app.routes.user_routes import user_bp


def register_routes(app: Flask) -> None:
    """Register all route blueprints on the Flask app."""
    app.register_blueprint(prediction_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(user_bp)
    app.register_blueprint(alert_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(history_bp)
    app.register_blueprint(machine_bp)
    app.register_blueprint(report_bp)
    app.register_blueprint(settings_bp)
