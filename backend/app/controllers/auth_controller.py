"""Request handlers for authentication endpoints."""
from flask import current_app, jsonify, make_response, request
from flask_jwt_extended import get_jwt_identity, set_refresh_cookies, unset_jwt_cookies

from app.services.auth_service import (
    AuthError,
    AuthValidationError,
    login_user,
    logout_user,
    refresh_access_token,
    register_user,
)


def register():
    """Handle public operator registration (account starts as pending)."""
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "JSON body required"}), 400

    try:
        user = register_user(data)
    except AuthValidationError as err:
        return jsonify({"error": "Registration failed", "errors": err.errors}), err.status_code

    return jsonify({
        "message": "Registration submitted. An administrator must approve your account before login.",
        "user": user,
    }), 201


def login():
    """Authenticate user, returning access token in JSON and refresh token in httpOnly cookie."""
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "JSON body required"}), 400

    try:
        access_token, refresh_token, user = login_user(data)
    except AuthError as err:
        return jsonify({"error": err.message}), err.status_code

    resp = make_response(jsonify({
        "access_token": access_token,
        "token_type": "Bearer",
        "user": user,
    }), 200)
    set_refresh_cookies(resp, refresh_token)
    return resp


def refresh():
    """Issue a new access token from the httpOnly refresh cookie."""
    cookie_name = current_app.config.get("JWT_REFRESH_COOKIE_NAME", "refresh_token_cookie")
    raw_token = request.cookies.get(cookie_name)
    user_id = get_jwt_identity()

    try:
        access_token = refresh_access_token(user_id, raw_token)
    except AuthError as err:
        return jsonify({"error": err.message}), err.status_code

    return jsonify({"access_token": access_token, "token_type": "Bearer"}), 200


def logout():
    """Revoke refresh token in MongoDB and clear refresh cookie."""
    cookie_name = current_app.config.get("JWT_REFRESH_COOKIE_NAME", "refresh_token_cookie")
    raw_token = request.cookies.get(cookie_name)
    logout_user(raw_token)

    resp = make_response(jsonify({"message": "Logged out successfully"}), 200)
    unset_jwt_cookies(resp)
    return resp
