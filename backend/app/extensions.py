"""Flask extensions and MongoDB client initialization."""
from typing import Any, Dict, Optional

from flask_cors import CORS
from flask_jwt_extended import JWTManager
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from pymongo import MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError

from app.utils.helpers import DatabaseUnavailableError

jwt = JWTManager()
limiter = Limiter(key_func=get_remote_address)
cors = CORS()

_mongo_client: Optional[MongoClient] = None
_mongo_db: Optional[Database] = None
_mongo_error: Optional[str] = None
_indexes_ready: bool = False


def init_mongo(app) -> Optional[Database]:
    """Initialize pymongo client without failing app startup if Atlas is unreachable."""
    global _mongo_client, _mongo_db, _mongo_error, _indexes_ready

    _mongo_client = None
    _mongo_db = None
    _mongo_error = None
    _indexes_ready = False

    injected_client = app.config.get("MONGO_CLIENT")
    db_name = app.config.get("MONGODB_DB", "predictx")

    if injected_client is not None:
        _mongo_client = injected_client
        _mongo_db = _mongo_client[db_name]
        app.extensions["mongo_client"] = _mongo_client
        app.extensions["mongo_db"] = _mongo_db
        from app.models import ensure_all_indexes

        ensure_all_indexes(_mongo_db)
        _indexes_ready = True
        return _mongo_db

    uri = app.config.get("MONGODB_URI", "").strip()
    if not uri:
        _mongo_error = "MONGODB_URI is not configured"
        app.logger.warning(_mongo_error)
        return None

    timeout_ms = int(app.config.get("MONGO_CONNECT_TIMEOUT_MS", 3000))
    client = None
    try:
        client = MongoClient(
            uri,
            serverSelectionTimeoutMS=timeout_ms,
            connectTimeoutMS=timeout_ms,
            socketTimeoutMS=timeout_ms,
            tz_aware=True,
        )
        client.admin.command("ping")
        _mongo_client = client
        _mongo_db = client[db_name]
        app.extensions["mongo_client"] = _mongo_client
        app.extensions["mongo_db"] = _mongo_db
        from app.models import ensure_all_indexes

        ensure_all_indexes(_mongo_db)
        _indexes_ready = True
        return _mongo_db
    except PyMongoError as exc:
        _mongo_client = client
        _mongo_db = client[db_name] if client is not None else None
        _mongo_error = f"Database unreachable: {type(exc).__name__}"
        app.logger.warning(
            "MongoDB ping failed at startup (%s); API starting in degraded DB mode",
            type(exc).__name__,
        )
        if _mongo_client is not None:
            app.extensions["mongo_client"] = _mongo_client
            app.extensions["mongo_db"] = _mongo_db
        return None
    except Exception as exc:
        _mongo_error = f"Database configuration error: {type(exc).__name__}"
        app.logger.warning(
            "MongoDB initialization failed (%s); API starting in degraded DB mode",
            type(exc).__name__,
        )
        return None


def get_db() -> Optional[Database]:
    """Return the active MongoDB database handle, or None if unconfigured."""
    return _mongo_db


def require_db() -> Database:
    """Return the active MongoDB database handle or raise DatabaseUnavailableError."""
    if _mongo_db is None:
        raise DatabaseUnavailableError(_mongo_error or "Database is not available")
    return _mongo_db


def are_indexes_ready() -> bool:
    """Return True if startup indexes were ensured on the connected database."""
    return _indexes_ready


def check_db_health() -> Dict[str, Any]:
    """Check current MongoDB connectivity without leaking connection credentials."""
    if _mongo_client is None or _mongo_db is None:
        return {
            "connected": False,
            "status": "unavailable",
            "database": None,
            "error": _mongo_error or "Database client not initialized",
        }

    try:
        _mongo_client.admin.command("ping")
        return {
            "connected": True,
            "status": "connected",
            "database": _mongo_db.name,
            "error": None,
        }
    except Exception as exc:
        return {
            "connected": False,
            "status": "unavailable",
            "database": _mongo_db.name,
            "error": f"Database unreachable ({type(exc).__name__})",
        }
