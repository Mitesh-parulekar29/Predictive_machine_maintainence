"""Refresh token repository for the `refresh_tokens` MongoDB collection."""
from datetime import datetime
from typing import Any, Dict, Optional

from pymongo import ASCENDING
from pymongo.database import Database

from app.extensions import require_db
from app.utils.helpers import ensure_utc, parse_object_id, serialize_doc, utc_now

COLLECTION = "refresh_tokens"


def ensure_indexes(db: Database) -> None:
    """Create TTL and lookup indexes on the refresh_tokens collection."""
    col = db[COLLECTION]
    col.create_index([("expires_at", ASCENDING)], expireAfterSeconds=0, name="idx_refresh_tokens_ttl")
    col.create_index([("token_hash", ASCENDING)], unique=True, name="idx_refresh_tokens_hash_unique")
    col.create_index([("user_id", ASCENDING)], name="idx_refresh_tokens_user_id")


def create_token(*, user_id: str, token_hash: str, expires_at: datetime) -> Dict[str, Any]:
    """Store a hashed refresh token record with expiration."""
    db = require_db()
    doc = {
        "user_id": parse_object_id(user_id) or user_id,
        "token_hash": token_hash,
        "expires_at": ensure_utc(expires_at),
        "revoked": False,
        "created_at": utc_now(),
    }
    res = db[COLLECTION].insert_one(doc)
    doc["_id"] = res.inserted_id
    return serialize_doc(doc)


def find_active_by_hash(token_hash: str) -> Optional[Dict[str, Any]]:
    """Return an active (non-revoked, non-expired) refresh token record by hash."""
    db = require_db()
    doc = db[COLLECTION].find_one({"token_hash": token_hash, "revoked": False})
    if doc is None:
        return None
    expires_at = ensure_utc(doc.get("expires_at"))
    if expires_at is not None and expires_at <= utc_now():
        return None
    return serialize_doc(doc)


def revoke_by_hash(token_hash: str) -> bool:
    """Revoke a refresh token by its hash. Returns True if modified."""
    db = require_db()
    res = db[COLLECTION].update_one(
        {"token_hash": token_hash, "revoked": False},
        {"$set": {"revoked": True}},
    )
    return res.modified_count > 0


def revoke_all_for_user(user_id: str) -> int:
    """Revoke all active refresh tokens belonging to a user."""
    uid = parse_object_id(user_id) or user_id
    db = require_db()
    res = db[COLLECTION].update_many(
        {"user_id": uid, "revoked": False},
        {"$set": {"revoked": True}},
    )
    return int(res.modified_count)
