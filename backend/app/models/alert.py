"""Alert repository for the `alerts` MongoDB collection."""
from typing import Any, Dict, List, Optional, Tuple

from pymongo import ASCENDING, DESCENDING
from pymongo.database import Database

from app.extensions import require_db
from app.utils.helpers import parse_object_id, serialize_doc, serialize_docs, utc_now

COLLECTION = "alerts"


def ensure_indexes(db: Database) -> None:
    """Create required indexes on the alerts collection."""
    col = db[COLLECTION]
    col.create_index([("created_at", DESCENDING)], name="idx_alerts_created_at")
    col.create_index([("acknowledged", ASCENDING), ("resolved", ASCENDING)], name="idx_alerts_ack_resolved")
    col.create_index([("machine_id", ASCENDING)], name="idx_alerts_machine_id")


def create_alert(
    *,
    machine_id: str,
    prediction_id: str,
    severity: str,
    title: str,
    description: str,
) -> Dict[str, Any]:
    """Insert a new alert record and return it serialized."""
    db = require_db()
    doc = {
        "machine_id": machine_id.strip(),
        "prediction_id": parse_object_id(prediction_id) or prediction_id,
        "severity": severity,
        "title": title,
        "description": description,
        "acknowledged": False,
        "resolved": False,
        "acknowledged_at": None,
        "acknowledged_by": None,
        "resolved_at": None,
        "resolved_by": None,
        "created_at": utc_now(),
    }
    res = db[COLLECTION].insert_one(doc)
    doc["_id"] = res.inserted_id
    return serialize_doc(doc)


def find_by_id(alert_id: str) -> Optional[Dict[str, Any]]:
    """Find an alert by ObjectId string."""
    oid = parse_object_id(alert_id)
    if oid is None:
        return None
    db = require_db()
    return serialize_doc(db[COLLECTION].find_one({"_id": oid}))


def list_alerts(
    *,
    acknowledged: Optional[bool] = None,
    resolved: Optional[bool] = None,
    machine_id: Optional[str] = None,
    skip: int = 0,
    limit: int = 50,
) -> Tuple[List[Dict[str, Any]], int]:
    """List alerts with optional acknowledged/resolved/machine_id filters."""
    db = require_db()
    query: Dict[str, Any] = {}
    if acknowledged is not None:
        query["acknowledged"] = acknowledged
    if resolved is not None:
        query["resolved"] = resolved
    if machine_id:
        query["machine_id"] = machine_id.strip()

    total = int(db[COLLECTION].count_documents(query))
    cursor = db[COLLECTION].find(query).sort("created_at", DESCENDING).skip(skip)
    if limit > 0:
        cursor = cursor.limit(limit)
    return serialize_docs(cursor), total


def update_alert_status(
    alert_id: str,
    *,
    acknowledged: Optional[bool] = None,
    resolved: Optional[bool] = None,
    actor_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Update acknowledged and/or resolved flags on an alert."""
    oid = parse_object_id(alert_id)
    if oid is None:
        return None
    db = require_db()
    now = utc_now()
    actor = parse_object_id(actor_id) if actor_id else actor_id
    updates: Dict[str, Any] = {}

    if acknowledged is not None:
        updates["acknowledged"] = acknowledged
        updates["acknowledged_at"] = now if acknowledged else None
        updates["acknowledged_by"] = actor if acknowledged else None

    if resolved is not None:
        updates["resolved"] = resolved
        updates["resolved_at"] = now if resolved else None
        updates["resolved_by"] = actor if resolved else None
        if resolved and acknowledged is None:
            updates["acknowledged"] = True
            updates["acknowledged_at"] = now
            updates["acknowledged_by"] = actor

    if not updates:
        return find_by_id(alert_id)

    res = db[COLLECTION].update_one({"_id": oid}, {"$set": updates})
    if res.matched_count == 0:
        return None
    return find_by_id(alert_id)
