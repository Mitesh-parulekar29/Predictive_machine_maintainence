"""Settings repository for the `settings` MongoDB collection."""
from typing import Any, Dict, Optional

from pymongo import ASCENDING
from pymongo.database import Database

from app.extensions import require_db
from app.utils.helpers import parse_object_id, serialize_doc, utc_now

COLLECTION = "settings"

DEFAULT_SETTINGS = {
    "temperature_unit": "C",
    "dashboard_refresh": 30,
    "notifications": {
        "critical_alerts": True,
        "warning_alerts": True,
        "email_digest": False,
    },
}


def ensure_indexes(db: Database) -> None:
    """Create required indexes on the settings collection."""
    col = db[COLLECTION]
    col.create_index([("user_id", ASCENDING)], unique=True, name="idx_settings_user_id_unique")


def get_by_user_id(user_id: str) -> Optional[Dict[str, Any]]:
    """Fetch settings document for a user, or None if not saved yet."""
    uid = parse_object_id(user_id) or user_id
    db = require_db()
    return serialize_doc(db[COLLECTION].find_one({"user_id": uid}))


def upsert_by_user_id(user_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
    """Create or update per-user settings and return the serialized document."""
    uid = parse_object_id(user_id) or user_id
    db = require_db()
    now = utc_now()
    existing = db[COLLECTION].find_one({"user_id": uid})
    if existing is None:
        doc = {
            "user_id": uid,
            "temperature_unit": updates.get("temperature_unit", DEFAULT_SETTINGS["temperature_unit"]),
            "dashboard_refresh": updates.get("dashboard_refresh", DEFAULT_SETTINGS["dashboard_refresh"]),
            "notifications": {
                **DEFAULT_SETTINGS["notifications"],
                **(updates.get("notifications") or {}),
            },
            "updated_at": now,
        }
        res = db[COLLECTION].insert_one(doc)
        doc["_id"] = res.inserted_id
        return serialize_doc(doc)

    merged_updates = {**updates, "updated_at": now}
    if "notifications" in updates and isinstance(updates["notifications"], dict):
        merged_updates["notifications"] = {
            **(existing.get("notifications") or DEFAULT_SETTINGS["notifications"]),
            **updates["notifications"],
        }
    db[COLLECTION].update_one({"_id": existing["_id"]}, {"$set": merged_updates})
    return serialize_doc(db[COLLECTION].find_one({"_id": existing["_id"]}))
