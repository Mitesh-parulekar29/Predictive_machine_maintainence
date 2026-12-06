"""Request handlers for admin user management endpoints."""
from flask import g, jsonify, request

from app.services.auth_service import AuthValidationError
from app.services.user_service import (
    UserActionError,
    approve_user,
    change_user_role,
    disable_user,
    enable_user,
    list_users,
    update_own_profile,
)


def get_me():
    """Return the authenticated user's profile (including role for display)."""
    return jsonify({"user": g.current_user}), 200


def update_me():
    """Update the authenticated user's full_name and/or email."""
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "JSON body required"}), 400
    try:
        updated = update_own_profile(g.current_user, data)
    except AuthValidationError as err:
        return jsonify({"error": "Profile update failed", "errors": err.errors}), err.status_code
    except UserActionError as err:
        return jsonify({"error": err.message}), err.status_code
    return jsonify({"message": "Profile updated", "user": updated}), 200


def get_users():
    """List users, optionally filtered by ?status=pending|active|disabled."""
    status = request.args.get("status")
    try:
        users = list_users(status=status)
    except UserActionError as err:
        return jsonify({"error": err.message}), err.status_code
    return jsonify({"users": users}), 200


def approve(user_id: str):
    """Approve a pending user account."""
    try:
        updated = approve_user(user_id, g.current_user["id"])
    except UserActionError as err:
        return jsonify({"error": err.message}), err.status_code
    return jsonify({"message": "User approved", "user": updated}), 200


def disable(user_id: str):
    """Disable a user account."""
    try:
        updated = disable_user(user_id, g.current_user["id"])
    except UserActionError as err:
        return jsonify({"error": err.message}), err.status_code
    return jsonify({"message": "User disabled", "user": updated}), 200


def enable(user_id: str):
    """Re-enable a disabled user account."""
    try:
        updated = enable_user(user_id, g.current_user["id"])
    except UserActionError as err:
        return jsonify({"error": err.message}), err.status_code
    return jsonify({"message": "User enabled", "user": updated}), 200


def update_role(user_id: str):
    """Update a user's role."""
    data = request.get_json(silent=True)
    if data is None or "role" not in data:
        return jsonify({"error": "role is required"}), 400
    try:
        updated = change_user_role(user_id, data["role"], g.current_user["id"])
    except UserActionError as err:
        return jsonify({"error": err.message}), err.status_code
    return jsonify({"message": "User role updated", "user": updated}), 200
