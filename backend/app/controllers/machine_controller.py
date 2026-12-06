"""Request handlers for machine inventory CRUD endpoints."""
from typing import Any, Dict, Optional

from flask import jsonify, request
from pymongo.errors import DuplicateKeyError

from app.models import machine as machine_repo
from app.utils.validators import MACHINE_TYPES

_MACHINE_TYPE_LOOKUP = {t.lower(): t for t in MACHINE_TYPES}


def _normalize_machine_type(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    return _MACHINE_TYPE_LOOKUP.get(raw.strip().lower())


def list_machines():
    """List registered machines, optionally filtered by machine_type."""
    raw_type = request.args.get("machine_type")
    machine_type = None
    if raw_type is not None and raw_type.strip():
        machine_type = _normalize_machine_type(raw_type)
        if machine_type is None:
            return jsonify({"error": "Invalid machine_type"}), 400

    machines = machine_repo.list_machines(machine_type=machine_type)
    return jsonify({"machines": machines, "total": len(machines)}), 200


def create_machine():
    """Register a new machine with user-entered machine_id."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "JSON body required"}), 400

    errors: Dict[str, str] = {}
    machine_id = data.get("machine_id")
    if not isinstance(machine_id, str) or not machine_id.strip():
        errors["machine_id"] = "machine_id is required"

    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        errors["name"] = "name is required"

    machine_type = _normalize_machine_type(data.get("machine_type"))
    if machine_type is None:
        errors["machine_type"] = "machine_type must be a valid equipment type"

    if errors:
        return jsonify({"error": "Validation failed", "errors": errors}), 400

    if machine_repo.find_by_machine_id(machine_id.strip()) is not None:
        return jsonify({"error": "Machine already exists", "errors": {"machine_id": "machine_id already exists"}}), 409

    try:
        created = machine_repo.create_machine(
            machine_id=machine_id.strip(),
            name=name.strip(),
            machine_type=machine_type,
        )
    except DuplicateKeyError:
        return jsonify({"error": "Machine already exists", "errors": {"machine_id": "machine_id already exists"}}), 409

    return jsonify({"machine": created}), 201


def get_machine(identifier: str):
    """Fetch a single machine by ObjectId or user-entered machine_id."""
    machine = machine_repo.find_by_identifier(identifier)
    if machine is None:
        return jsonify({"error": "Machine not found"}), 404
    return jsonify({"machine": machine}), 200


def update_machine(identifier: str):
    """Update name, machine_type, or machine_id for an existing machine."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "JSON body required"}), 400

    updates: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    if "machine_id" in data:
        if not isinstance(data["machine_id"], str) or not data["machine_id"].strip():
            errors["machine_id"] = "machine_id must be a non-empty string"
        else:
            updates["machine_id"] = data["machine_id"].strip()

    if "name" in data:
        if not isinstance(data["name"], str) or not data["name"].strip():
            errors["name"] = "name must be a non-empty string"
        else:
            updates["name"] = data["name"].strip()

    if "machine_type" in data:
        normalized = _normalize_machine_type(data["machine_type"])
        if normalized is None:
            errors["machine_type"] = "machine_type must be a valid equipment type"
        else:
            updates["machine_type"] = normalized

    if errors:
        return jsonify({"error": "Validation failed", "errors": errors}), 400
    if not updates:
        return jsonify({"error": "No valid fields provided for update"}), 400

    try:
        updated = machine_repo.update_machine(identifier, updates)
    except DuplicateKeyError:
        return jsonify({"error": "Machine already exists", "errors": {"machine_id": "machine_id already exists"}}), 409

    if updated is None:
        return jsonify({"error": "Machine not found"}), 404
    return jsonify({"machine": updated}), 200


def delete_machine(identifier: str):
    """Delete a machine by ObjectId or machine_id."""
    if not machine_repo.delete_machine(identifier):
        return jsonify({"error": "Machine not found"}), 404
    return jsonify({"message": "Machine deleted"}), 200
