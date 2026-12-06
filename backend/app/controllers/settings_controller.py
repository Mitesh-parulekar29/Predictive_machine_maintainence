"""Request handlers for per-user application settings."""
from typing import Any, Dict

from flask import g, jsonify, request

from app.models import settings as settings_repo

ALLOWED_TEMP_UNITS = {"C", "K", "F"}
ALLOWED_NOTIFICATION_KEYS = {"critical_alerts", "warning_alerts", "email_digest"}


def get_settings():
    """Return current user's preferences (or defaults if none stored yet)."""
    user_id = g.current_user["id"]
    doc = settings_repo.get_by_user_id(user_id)
    if doc is None:
        return jsonify({
            "settings": {
                "user_id": user_id,
                **settings_repo.DEFAULT_SETTINGS,
            }
        }), 200
    return jsonify({"settings": doc}), 200


def update_settings():
    """Validate and update per-user preferences."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "JSON body required"}), 400

    updates: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    if "temperature_unit" in data:
        raw_unit = data["temperature_unit"]
        if not isinstance(raw_unit, str) or raw_unit.strip().upper() not in ALLOWED_TEMP_UNITS:
            errors["temperature_unit"] = "temperature_unit must be C, K, or F"
        else:
            updates["temperature_unit"] = raw_unit.strip().upper()

    if "dashboard_refresh" in data:
        refresh = data["dashboard_refresh"]
        if isinstance(refresh, bool) or not isinstance(refresh, int) or not (5 <= refresh <= 3600):
            errors["dashboard_refresh"] = "dashboard_refresh must be an integer between 5 and 3600 seconds"
        else:
            updates["dashboard_refresh"] = refresh

    if "notifications" in data:
        notif = data["notifications"]
        if not isinstance(notif, dict):
            errors["notifications"] = "notifications must be an object"
        else:
            cleaned_notif: Dict[str, bool] = {}
            for k, v in notif.items():
                if k not in ALLOWED_NOTIFICATION_KEYS:
                    errors["notifications"] = f"Unknown notification preference: {k}"
                    break
                if not isinstance(v, bool):
                    errors["notifications"] = f"Notification setting '{k}' must be a boolean"
                    break
                cleaned_notif[k] = v
            if "notifications" not in errors:
                updates["notifications"] = cleaned_notif

    if errors:
        return jsonify({"error": "Validation failed", "errors": errors}), 400
    if not updates:
        return jsonify({"error": "No valid settings fields provided"}), 400

    saved = settings_repo.upsert_by_user_id(g.current_user["id"], updates)
    return jsonify({"message": "Settings updated", "settings": saved}), 200
