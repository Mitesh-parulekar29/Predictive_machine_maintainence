"""User management service, RBAC decorators, and CLI user creation."""
from functools import wraps
from typing import Any, Dict, List, Optional

from flask import g, jsonify
from flask_jwt_extended import get_jwt_identity, verify_jwt_in_request
from pymongo.errors import DuplicateKeyError
from werkzeug.security import generate_password_hash

from app.models import refresh_token as refresh_token_repo
from app.models import user as user_repo
from app.services.auth_service import EMAIL_RE, AuthValidationError, validate_registration_fields
from app.utils.helpers import utc_now

VALID_ROLES = ("admin", "operator")
VALID_STATUSES = ("pending", "active", "disabled")


class UserActionError(Exception):
    """Raised when an admin/user operation violates domain rules."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def active_user_required(fn):
    """Require a valid JWT access token belonging to an active user."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        verify_jwt_in_request()
        user_id = get_jwt_identity()
        current_user = user_repo.find_by_id(user_id)
        if current_user is None:
            return jsonify({"error": "User not found"}), 401
        if current_user.get("status") != "active":
            return jsonify({"error": "Account is not active"}), 403
        g.current_user = current_user
        return fn(*args, **kwargs)

    return wrapper


def admin_required(fn):
    """Require an active authenticated user with role='admin'."""

    @wraps(fn)
    @active_user_required
    def wrapper(*args, **kwargs):
        if g.current_user.get("role") != "admin":
            return jsonify({"error": "Admin privileges required"}), 403
        return fn(*args, **kwargs)

    return wrapper


def list_users(status: Optional[str] = None) -> List[Dict[str, Any]]:
    """List users, validating optional status filter."""
    if status is not None and status not in VALID_STATUSES:
        raise UserActionError(f"Invalid status filter. Must be one of: {', '.join(VALID_STATUSES)}", 400)
    return user_repo.list_users(status=status)


def approve_user(target_user_id: str, admin_user_id: str) -> Dict[str, Any]:
    """Approve a pending user account."""
    target = user_repo.find_by_id(target_user_id)
    if target is None:
        raise UserActionError("User not found", 404)
    if target["status"] == "active":
        raise UserActionError("User is already active", 400)
    if target["status"] == "disabled":
        raise UserActionError("Disabled accounts must be re-enabled via /enable", 400)

    updated = user_repo.update_status(
        target_user_id,
        "active",
        approved_by=admin_user_id,
        approved_at=utc_now(),
    )
    return updated


def disable_user(target_user_id: str, admin_user_id: str) -> Dict[str, Any]:
    """Disable a user account, protecting self and the last active admin."""
    if target_user_id == admin_user_id:
        raise UserActionError("Admins cannot disable their own account", 400)

    target = user_repo.find_by_id(target_user_id)
    if target is None:
        raise UserActionError("User not found", 404)

    if target["role"] == "admin" and target["status"] == "active":
        if user_repo.count_active_admins() <= 1:
            raise UserActionError("Cannot disable the last active admin", 400)

    updated = user_repo.update_status(target_user_id, "disabled")
    refresh_token_repo.revoke_all_for_user(target_user_id)
    return updated


def enable_user(target_user_id: str, admin_user_id: str) -> Dict[str, Any]:
    """Re-enable a disabled user account."""
    target = user_repo.find_by_id(target_user_id)
    if target is None:
        raise UserActionError("User not found", 404)
    if target["status"] == "pending":
        raise UserActionError("Pending accounts must be approved via /approve", 400)
    if target["status"] == "active":
        raise UserActionError("User is already active", 400)

    approved_by = target.get("approved_by") or admin_user_id
    approved_at = utc_now() if target.get("approved_at") is None else None
    return user_repo.update_status(
        target_user_id,
        "active",
        approved_by=approved_by if approved_at else None,
        approved_at=approved_at,
    )


def change_user_role(target_user_id: str, new_role: Any, admin_user_id: str) -> Dict[str, Any]:
    """Change a user's role, protecting self-demotion and the last active admin."""
    if new_role not in VALID_ROLES:
        raise UserActionError(f"Role must be one of: {', '.join(VALID_ROLES)}", 400)

    target = user_repo.find_by_id(target_user_id)
    if target is None:
        raise UserActionError("User not found", 404)

    if target_user_id == admin_user_id and new_role != "admin":
        raise UserActionError("Admins cannot demote their own account", 400)

    if target["role"] == "admin" and target["status"] == "active" and new_role != "admin":
        if user_repo.count_active_admins() <= 1:
            raise UserActionError("Cannot demote the last active admin", 400)

    return user_repo.update_role(target_user_id, new_role)


def update_own_profile(current_user: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
    """Update authenticated user's own profile (full_name, email). Role is read-only."""
    if not isinstance(data, dict):
        raise UserActionError("JSON body required", 400)

    if "role" in data and data["role"] != current_user["role"]:
        raise UserActionError("Role cannot be changed from profile settings", 403)
    if "status" in data and data["status"] != current_user["status"]:
        raise UserActionError("Status cannot be changed from profile settings", 403)

    updates: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    if "full_name" in data:
        full_name = data["full_name"]
        if not isinstance(full_name, str) or not full_name.strip():
            errors["full_name"] = "Full name is required"
        else:
            updates["full_name"] = full_name.strip()

    if "email" in data:
        raw_email = data["email"]
        if not isinstance(raw_email, str) or not EMAIL_RE.match(raw_email.strip()):
            errors["email"] = "Valid email address is required"
        else:
            normalized_email = raw_email.strip().lower()
            existing = user_repo.find_by_email(normalized_email)
            if existing is not None and existing["id"] != current_user["id"]:
                raise AuthValidationError({"email": "Email already registered"}, status_code=409)
            updates["email"] = normalized_email

    if errors:
        raise AuthValidationError(errors, status_code=400)
    if not updates:
        return current_user

    try:
        return user_repo.update_profile(current_user["id"], updates)
    except DuplicateKeyError:
        raise AuthValidationError({"email": "Email already registered"}, status_code=409)


def create_cli_user(
    *,
    username: str,
    email: str,
    full_name: str,
    password: str,
    role: str = "operator",
) -> Dict[str, Any]:
    """Create an active user via CLI (used for bootstrapping the first admin)."""
    if role not in VALID_ROLES:
        raise UserActionError(f"Role must be one of: {', '.join(VALID_ROLES)}", 400)

    clean = validate_registration_fields(
        {
            "username": username,
            "email": email,
            "full_name": full_name,
            "password": password,
        },
        require_confirm=False,
    )

    if user_repo.find_by_username(clean["username"]) is not None:
        raise AuthValidationError({"username": "Username already taken"}, status_code=409)
    if user_repo.find_by_email(clean["email"]) is not None:
        raise AuthValidationError({"email": "Email already registered"}, status_code=409)

    try:
        return user_repo.create_user(
            username=clean["username"],
            email=clean["email"],
            full_name=clean["full_name"],
            password_hash=generate_password_hash(clean["password"]),
            role=role,
            status="active",
            approved_at=utc_now(),
        )
    except DuplicateKeyError:
        raise AuthValidationError({"account": "Username or email already exists"}, status_code=409)
