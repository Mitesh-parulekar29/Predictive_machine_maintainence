"""HTTP routes for admin user management endpoints."""
from flask import Blueprint

from app.controllers import user_controller
from app.services.user_service import active_user_required, admin_required

user_bp = Blueprint("users", __name__, url_prefix="/api/users")


@user_bp.route("/me", methods=["GET"])
@active_user_required
def get_me():
    return user_controller.get_me()


@user_bp.route("/me", methods=["PUT"])
@active_user_required
def update_me():
    return user_controller.update_me()


@user_bp.route("", methods=["GET"])
@admin_required
def list_users():
    return user_controller.get_users()


@user_bp.route("/<user_id>/approve", methods=["POST"])
@admin_required
def approve_user(user_id):
    return user_controller.approve(user_id)


@user_bp.route("/<user_id>/disable", methods=["POST"])
@admin_required
def disable_user(user_id):
    return user_controller.disable(user_id)


@user_bp.route("/<user_id>/enable", methods=["POST"])
@admin_required
def enable_user(user_id):
    return user_controller.enable(user_id)


@user_bp.route("/<user_id>/role", methods=["PUT"])
@admin_required
def update_role(user_id):
    return user_controller.update_role(user_id)
