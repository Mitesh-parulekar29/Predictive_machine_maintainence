"""User repository for the `users` MongoDB collection."""
from datetime import datetime
from typing import Any, Dict, List, Optional

from pymongo import ASCENDING
from pymongo.database import Database

from app.extensions import require_db
from app.utils.helpers import parse_object_id, serialize_doc, serialize_docs, utc_now

COLLECTION = "users"


def ensure_indexes(db: Database) -> None:
    """Create required indexes on the users collection."""
    col = db[COLLECTION]
    col.create_index([("username", ASCENDING)], unique=True, name="idx_users_username_unique")
    col.create_index([("email", ASCENDING)], unique=True, name="idx_users_email_unique")
    col.create_index([("status", ASCENDING)], name="idx_users_status")


def _serialize_user(doc: Optional[Dict[str, Any]], include_password: bool = False) -> Optional[Dict[str, Any]]:
    exclude = () if include_password else ("password_hash",)
    return serialize_doc(doc, exclude=exclude)


def create_user(
    *,
    username: str,
    email: str,
    full_name: str,
    password_hash: str,
    role: str = "operator",
    status: str = "pending",
    approved_at: Optional[datetime] = None,
    approved_by: Optional[str] = None,
) -> Dict[str, Any]:
    """Insert a new user document and return the serialized user (without password_hash)."""
    db = require_db()
    doc = {
        "username": username.strip(),
        "email": email.strip().lower(),
        "full_name": full_name.strip(),
        "role": role,
        "status": status,
        "password_hash": password_hash,
        "created_at": utc_now(),
        "approved_at": approved_at,
        "approved_by": parse_object_id(approved_by) if approved_by else None,
    }
    res = db[COLLECTION].insert_one(doc)
    doc["_id"] = res.inserted_id
    return _serialize_user(doc, include_password=False)


def find_by_id(user_id: str, include_password: bool = False) -> Optional[Dict[str, Any]]:
    """Find a user by string ObjectId."""
    oid = parse_object_id(user_id)
    if oid is None:
        return None
    db = require_db()
    doc = db[COLLECTION].find_one({"_id": oid})
    return _serialize_user(doc, include_password=include_password)


def find_by_username(username: str, include_password: bool = False) -> Optional[Dict[str, Any]]:
    """Find a user by exact username."""
    db = require_db()
    doc = db[COLLECTION].find_one({"username": username.strip()})
    return _serialize_user(doc, include_password=include_password)


def find_by_email(email: str, include_password: bool = False) -> Optional[Dict[str, Any]]:
    """Find a user by normalized lowercase email."""
    db = require_db()
    doc = db[COLLECTION].find_one({"email": email.strip().lower()})
    return _serialize_user(doc, include_password=include_password)


def list_users(status: Optional[str] = None) -> List[Dict[str, Any]]:
    """List users, optionally filtered by status, ordered by created_at descending."""
    db = require_db()
    query: Dict[str, Any] = {}
    if status:
        query["status"] = status
    cursor = db[COLLECTION].find(query).sort("created_at", -1)
    return serialize_docs(cursor, exclude=("password_hash",))


def update_status(
    user_id: str,
    status: str,
    approved_by: Optional[str] = None,
    approved_at: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    """Update a user's status (and approval metadata when approving)."""
    oid = parse_object_id(user_id)
    if oid is None:
        return None
    db = require_db()
    fields: Dict[str, Any] = {"status": status}
    if approved_at is not None:
        fields["approved_at"] = approved_at
    if approved_by is not None:
        fields["approved_by"] = parse_object_id(approved_by) or approved_by
    db[COLLECTION].update_one({"_id": oid}, {"$set": fields})
    return find_by_id(user_id)


def update_role(user_id: str, role: str) -> Optional[Dict[str, Any]]:
    """Update a user's role."""
    oid = parse_object_id(user_id)
    if oid is None:
        return None
    db = require_db()
    db[COLLECTION].update_one({"_id": oid}, {"$set": {"role": role}})
    return find_by_id(user_id)


def update_profile(user_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Update allowed profile fields on a user document."""
    oid = parse_object_id(user_id)
    if oid is None:
        return None
    db = require_db()
    if not updates:
        return find_by_id(user_id)
    db[COLLECTION].update_one({"_id": oid}, {"$set": updates})
    return find_by_id(user_id)


def count_active_admins() -> int:
    """Count users who currently have role='admin' and status='active'."""
    db = require_db()
    return int(db[COLLECTION].count_documents({"role": "admin", "status": "active"}))
