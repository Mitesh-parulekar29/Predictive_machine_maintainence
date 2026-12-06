"""Authentication, registration, and refresh-token business logic."""
import hashlib
import re
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

from flask_jwt_extended import create_access_token, create_refresh_token, decode_token
from pymongo.errors import DuplicateKeyError
from werkzeug.security import check_password_hash, generate_password_hash

from app.models import refresh_token as refresh_token_repo
from app.models import user as user_repo
from app.utils.helpers import utc_now

USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,30}$")
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


class AuthValidationError(Exception):
    """Raised when registration or auth input fails field validation."""

    def __init__(self, errors: Dict[str, str], status_code: int = 400):
        super().__init__("Validation failed")
        self.errors = errors
        self.status_code = status_code


class AuthError(Exception):
    """Raised on authentication/authorization failure."""

    def __init__(self, message: str, status_code: int = 401):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def hash_token(raw_token: str) -> str:
    """Return a deterministic SHA-256 hex digest for storing refresh tokens."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def validate_registration_fields(data: Dict[str, Any], require_confirm: bool = False) -> Dict[str, str]:
    """Validate registration payload and return cleaned fields or raise AuthValidationError."""
    if not isinstance(data, dict):
        raise AuthValidationError({"body": "JSON object required"}, status_code=400)

    errors: Dict[str, str] = {}

    full_name = data.get("full_name")
    if not isinstance(full_name, str) or not full_name.strip():
        errors["full_name"] = "Full name is required"

    username = data.get("username")
    if not isinstance(username, str) or not USERNAME_RE.match(username.strip()):
        errors["username"] = "Username must be 3-30 characters (letters, digits, underscore)"

    email = data.get("email")
    if not isinstance(email, str) or not EMAIL_RE.match(email.strip()):
        errors["email"] = "Valid email address is required"

    password = data.get("password")
    if (
        not isinstance(password, str)
        or len(password) < 8
        or not any(ch.isalpha() for ch in password)
        or not any(ch.isdigit() for ch in password)
    ):
        errors["password"] = "Password must be at least 8 characters with at least one letter and one digit"

    confirm = data.get("confirm_password")
    if confirm is None and "confirmPassword" in data:
        confirm = data.get("confirmPassword")

    if confirm is not None or require_confirm:
        if password != confirm:
            errors["confirm_password"] = "Passwords do not match"

    if errors:
        raise AuthValidationError(errors, status_code=400)

    return {
        "full_name": full_name.strip(),
        "username": username.strip(),
        "email": email.strip().lower(),
        "password": password,
    }


def register_user(data: Dict[str, Any]) -> Dict[str, Any]:
    """Register a new operator account in pending status without logging in."""
    clean = validate_registration_fields(data, require_confirm=False)

    dup_errors: Dict[str, str] = {}
    if user_repo.find_by_username(clean["username"]) is not None:
        dup_errors["username"] = "Username already taken"
    if user_repo.find_by_email(clean["email"]) is not None:
        dup_errors["email"] = "Email already registered"
    if dup_errors:
        raise AuthValidationError(dup_errors, status_code=409)

    password_hash = generate_password_hash(clean["password"])
    try:
        return user_repo.create_user(
            username=clean["username"],
            email=clean["email"],
            full_name=clean["full_name"],
            password_hash=password_hash,
            role="operator",
            status="pending",
        )
    except DuplicateKeyError as exc:
        msg = str(exc)
        field_errors: Dict[str, str] = {}
        if "username" in msg:
            field_errors["username"] = "Username already taken"
        if "email" in msg:
            field_errors["email"] = "Email already registered"
        if not field_errors:
            field_errors["account"] = "Username or email already exists"
        raise AuthValidationError(field_errors, status_code=409)


def login_user(data: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    """Authenticate credentials first, then verify status, and issue JWT pair."""
    if not isinstance(data, dict):
        raise AuthError("JSON body required", status_code=400)

    username = data.get("username")
    password = data.get("password")
    if not isinstance(username, str) or not username.strip() or not isinstance(password, str) or not password:
        raise AuthError("Username and password are required", status_code=400)

    # Step 1: Verify username and password before inspecting account status.
    user_doc = user_repo.find_by_username(username.strip(), include_password=True)
    if user_doc is None or not check_password_hash(user_doc["password_hash"], password):
        raise AuthError("Invalid username or password", status_code=401)

    # Step 2: Check account status only after password verification succeeds.
    status = user_doc.get("status")
    if status == "pending":
        raise AuthError("Account is pending admin approval", status_code=403)
    if status == "disabled":
        raise AuthError("Account has been disabled", status_code=403)
    if status != "active":
        raise AuthError("Account is not active", status_code=403)

    safe_user = {k: v for k, v in user_doc.items() if k != "password_hash"}
    claims = {"role": safe_user["role"], "username": safe_user["username"]}
    access_token = create_access_token(identity=safe_user["id"], additional_claims=claims)
    refresh_token = create_refresh_token(identity=safe_user["id"], additional_claims=claims)

    decoded = decode_token(refresh_token)
    expires_at = datetime.fromtimestamp(decoded["exp"], tz=utc_now().tzinfo)
    refresh_token_repo.create_token(
        user_id=safe_user["id"],
        token_hash=hash_token(refresh_token),
        expires_at=expires_at,
    )

    return access_token, refresh_token, safe_user


def refresh_access_token(user_id: str, raw_refresh_token: Optional[str]) -> str:
    """Validate stored refresh token and active user status, returning a new access token."""
    if not raw_refresh_token:
        raise AuthError("Refresh token missing", status_code=401)

    token_record = refresh_token_repo.find_active_by_hash(hash_token(raw_refresh_token))
    if token_record is None or token_record.get("user_id") != user_id:
        raise AuthError("Refresh token is invalid or revoked", status_code=401)

    user_doc = user_repo.find_by_id(user_id)
    if user_doc is None or user_doc.get("status") != "active":
        raise AuthError("Account is not active", status_code=403)

    claims = {"role": user_doc["role"], "username": user_doc["username"]}
    return create_access_token(identity=user_doc["id"], additional_claims=claims)


def logout_user(raw_refresh_token: Optional[str]) -> None:
    """Revoke the provided refresh token in MongoDB if present."""
    if raw_refresh_token:
        refresh_token_repo.revoke_by_hash(hash_token(raw_refresh_token))
