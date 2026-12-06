"""Machine repository for the `machines` MongoDB collection."""
from typing import Any, Dict, List, Optional

from pymongo import ASCENDING
from pymongo.database import Database

from app.extensions import require_db
from app.utils.helpers import parse_object_id, serialize_doc, serialize_docs, utc_now

COLLECTION = "machines"


def ensure_indexes(db: Database) -> None:
    """Create required indexes on the machines collection."""
    col = db[COLLECTION]
    col.create_index([("machine_id", ASCENDING)], unique=True, name="idx_machines_machine_id_unique")


def _identifier_query(identifier: str) -> Dict[str, Any]:
    oid = parse_object_id(identifier)
    if oid is not None:
        return {"$or": [{"_id": oid}, {"machine_id": identifier.strip()}]}
    return {"machine_id": identifier.strip()}


def create_machine(*, machine_id: str, name: str, machine_type: str) -> Dict[str, Any]:
    """Insert a new machine document and return it serialized."""
    db = require_db()
    now = utc_now()
    doc = {
        "machine_id": machine_id.strip(),
        "name": name.strip(),
        "machine_type": machine_type,
        "created_at": now,
        "updated_at": now,
    }
    res = db[COLLECTION].insert_one(doc)
    doc["_id"] = res.inserted_id
    return serialize_doc(doc)


def find_by_identifier(identifier: str) -> Optional[Dict[str, Any]]:
    """Find a machine by either ObjectId string or user-entered machine_id."""
    db = require_db()
    doc = db[COLLECTION].find_one(_identifier_query(identifier))
    return serialize_doc(doc)


def find_by_machine_id(machine_id: str) -> Optional[Dict[str, Any]]:
    """Find a machine by its unique machine_id."""
    db = require_db()
    doc = db[COLLECTION].find_one({"machine_id": machine_id.strip()})
    return serialize_doc(doc)


def list_machines(machine_type: Optional[str] = None) -> List[Dict[str, Any]]:
    """List machines ordered by machine_id ascending."""
    db = require_db()
    query: Dict[str, Any] = {}
    if machine_type:
        query["machine_type"] = machine_type
    cursor = db[COLLECTION].find(query).sort("machine_id", ASCENDING)
    return serialize_docs(cursor)


def update_machine(identifier: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Update a machine by ObjectId or machine_id and return the updated document."""
    db = require_db()
    query = _identifier_query(identifier)
    existing = db[COLLECTION].find_one(query)
    if existing is None:
        return None
    fields = {**updates, "updated_at": utc_now()}
    db[COLLECTION].update_one({"_id": existing["_id"]}, {"$set": fields})
    updated = db[COLLECTION].find_one({"_id": existing["_id"]})
    return serialize_doc(updated)


def delete_machine(identifier: str) -> bool:
    """Delete a machine by ObjectId or machine_id. Returns True if a document was deleted."""
    db = require_db()
    res = db[COLLECTION].delete_one(_identifier_query(identifier))
    return res.deleted_count > 0
