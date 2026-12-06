"""Shared utility helpers for UTC datetimes, ObjectId handling, and JSON serialization."""
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from bson import ObjectId
from bson.errors import InvalidId


class DatabaseUnavailableError(Exception):
    """Raised when MongoDB is unconfigured or unreachable."""


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    """Attach UTC tzinfo to naive datetimes or convert aware datetimes to UTC."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_object_id(value: Any) -> Optional[ObjectId]:
    """Convert a string or ObjectId to ObjectId, returning None if invalid."""
    if isinstance(value, ObjectId):
        return value
    if not isinstance(value, str):
        return None
    try:
        return ObjectId(value.strip())
    except (InvalidId, TypeError):
        return None


def serialize_value(value: Any) -> Any:
    """Recursively convert MongoDB/Python types into JSON-safe values."""
    if isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, datetime):
        return ensure_utc(value).isoformat()
    if isinstance(value, dict):
        return {k: serialize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [serialize_value(item) for item in value]
    return value


def serialize_doc(doc: Optional[Dict[str, Any]], exclude: Iterable[str] = ()) -> Optional[Dict[str, Any]]:
    """Serialize a MongoDB document, converting _id to id string and ObjectIds/datetimes."""
    if doc is None:
        return None
    excluded = set(exclude)
    out: Dict[str, Any] = {}
    if "_id" in doc and "_id" not in excluded:
        out["id"] = str(doc["_id"])
    for key, val in doc.items():
        if key == "_id" or key in excluded:
            continue
        out[key] = serialize_value(val)
    return out


def serialize_docs(docs: Iterable[Dict[str, Any]], exclude: Iterable[str] = ()) -> List[Dict[str, Any]]:
    """Serialize an iterable of MongoDB documents."""
    excluded = tuple(exclude)
    return [serialize_doc(doc, exclude=excluded) for doc in docs if doc is not None]
