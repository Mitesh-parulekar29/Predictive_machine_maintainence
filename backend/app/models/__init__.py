"""MongoDB index initialization across all repository collections."""
from pymongo.database import Database

from app.models import alert, machine, prediction, refresh_token, settings, user


def ensure_all_indexes(db: Database) -> None:
    """Ensure indexes exist for all MongoDB collections."""
    user.ensure_indexes(db)
    machine.ensure_indexes(db)
    prediction.ensure_indexes(db)
    alert.ensure_indexes(db)
    settings.ensure_indexes(db)
    refresh_token.ensure_indexes(db)
