"""HTTP routes for authentication endpoints."""
from flask import Blueprint
from flask_jwt_extended import jwt_required, verify_jwt_in_request

from app.controllers import auth_controller
from app.extensions import limiter

auth_bp = Blueprint("auth", __name__, url_prefix="/api/auth")


@auth_bp.route("/register", methods=["POST"])
@limiter.limit("5 per hour")
def register():
    return auth_controller.register()


@auth_bp.route("/login", methods=["POST"])
@limiter.limit("10 per minute")
def login():
    return auth_controller.login()


@auth_bp.route("/refresh", methods=["POST"])
@jwt_required(refresh=True, locations=["cookies"])
def refresh():
    return auth_controller.refresh()


@auth_bp.route("/logout", methods=["POST"])
def logout():
    """Require either a valid refresh cookie or Bearer access token, then revoke refresh token."""
    try:
        verify_jwt_in_request(refresh=True, locations=["cookies"])
    except Exception:
        verify_jwt_in_request(locations=["headers"])
    return auth_controller.logout()
