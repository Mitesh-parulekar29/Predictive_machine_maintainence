"""Prediction repository for the `predictions` MongoDB collection."""
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from pymongo import ASCENDING, DESCENDING
from pymongo.database import Database

from app.extensions import require_db
from app.utils.helpers import parse_object_id, serialize_doc, serialize_docs, utc_now

COLLECTION = "predictions"


def ensure_indexes(db: Database) -> None:
    """Create required indexes on the predictions collection."""
    col = db[COLLECTION]
    col.create_index(
        [("created_at", DESCENDING), ("machine_id", ASCENDING)],
        name="idx_predictions_created_machine",
    )
    col.create_index(
        [("machine_id", ASCENDING), ("created_at", DESCENDING)],
        name="idx_predictions_machine_created",
    )


def create_prediction(
    *,
    machine_id: str,
    input_data: Dict[str, Any],
    failure_probability: float,
    maintenance_risk: str,
    status: str,
    top_factors: List[Dict[str, Any]],
    range_observations: List[Dict[str, Any]],
    recommendation: str,
    created_by: Optional[str] = None,
    created_at: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Insert a prediction record and return it serialized."""
    db = require_db()
    doc = {
        "machine_id": machine_id.strip(),
        "input": input_data,
        "failure_probability": failure_probability,
        "maintenance_risk": maintenance_risk,
        "status": status,
        "recommendation": recommendation,
        "top_factors": top_factors,
        "range_observations": range_observations,
        "created_at": created_at or utc_now(),
        "created_by": parse_object_id(created_by) if created_by else created_by,
    }
    res = db[COLLECTION].insert_one(doc)
    doc["_id"] = res.inserted_id
    return serialize_doc(doc)


def find_by_id(prediction_id: str) -> Optional[Dict[str, Any]]:
    """Find a prediction by its ObjectId string."""
    oid = parse_object_id(prediction_id)
    if oid is None:
        return None
    db = require_db()
    return serialize_doc(db[COLLECTION].find_one({"_id": oid}))


def list_predictions(
    *,
    filters: Optional[Dict[str, Any]] = None,
    sort_by: str = "created_at",
    sort_dir: int = -1,
    skip: int = 0,
    limit: int = 20,
) -> Tuple[List[Dict[str, Any]], int]:
    """Query predictions with optional filters, sorting, and pagination."""
    db = require_db()
    query = filters or {}
    total = int(db[COLLECTION].count_documents(query))
    cursor = db[COLLECTION].find(query).sort(sort_by, sort_dir).skip(skip)
    if limit > 0:
        cursor = cursor.limit(limit)
    return serialize_docs(cursor), total


def get_latest_per_machine() -> List[Dict[str, Any]]:
    """Return the most recent prediction document for each distinct machine_id."""
    db = require_db()
    pipeline = [
        {"$sort": {"created_at": -1, "_id": -1}},
        {"$group": {"_id": "$machine_id", "latest": {"$first": "$$ROOT"}}},
        {"$replaceRoot": {"newRoot": "$latest"}},
        {"$sort": {"created_at": -1}},
    ]
    return serialize_docs(db[COLLECTION].aggregate(pipeline))


def list_since(since_dt: datetime) -> List[Dict[str, Any]]:
    """Return all predictions created on or after `since_dt`."""
    db = require_db()
    cursor = db[COLLECTION].find({"created_at": {"$gte": since_dt}}).sort("created_at", ASCENDING)
    return serialize_docs(cursor)
