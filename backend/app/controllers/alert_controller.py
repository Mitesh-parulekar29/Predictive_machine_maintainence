"""Request handlers for alert endpoints."""
from typing import Optional

from flask import g, jsonify, request

from app.services.alert_service import AlertError, list_alerts, update_alert


def _parse_bool_arg(name: str) -> Optional[bool]:
    raw = request.args.get(name)
    if raw is None or raw == "":
        return None
    val = raw.strip().lower()
    if val in ("true", "1"):
        return True
    if val in ("false", "0"):
        return False
    raise AlertError(f"Query parameter '{name}' must be true or false", 400)


def get_alerts():
    """List alerts filtered by acknowledged, resolved, or machine_id."""
    try:
        acknowledged = _parse_bool_arg("acknowledged")
        resolved = _parse_bool_arg("resolved")
        page = request.args.get("page", default=1, type=int) or 1
        limit = request.args.get("limit", default=50, type=int) or 50
        machine_id = request.args.get("machine_id")
    except AlertError as err:
        return jsonify({"error": err.message}), err.status_code

    items, total = list_alerts(
        acknowledged=acknowledged,
        resolved=resolved,
        machine_id=machine_id,
        page=page,
        limit=limit,
    )
    return jsonify({
        "alerts": items,
        "total": total,
        "page": max(1, page),
        "limit": min(max(1, limit), 100),
    }), 200


def modify_alert(alert_id: str):
    """Acknowledge or resolve an alert."""
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "JSON body required"}), 400

    try:
        updated = update_alert(
            alert_id,
            acknowledged=data.get("acknowledged"),
            resolved=data.get("resolved"),
            actor_id=g.current_user["id"],
        )
    except AlertError as err:
        return jsonify({"error": err.message}), err.status_code

    return jsonify({"message": "Alert updated", "alert": updated}), 200
