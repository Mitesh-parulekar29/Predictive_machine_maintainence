"""Phase 2 tests: MongoDB startup indexes, UTC/ObjectId serialization, and repositories."""
from datetime import datetime, timedelta, timezone

import mongomock
import pytest
from pymongo.errors import DuplicateKeyError

from app import create_app
from app.extensions import are_indexes_ready, get_db, require_db
from app.models import alert as alert_repo
from app.models import machine as machine_repo
from app.models import prediction as prediction_repo
from app.models import refresh_token as refresh_token_repo
from app.models import settings as settings_repo
from app.models import user as user_repo
from app.utils.helpers import DatabaseUnavailableError, utc_now


@pytest.fixture()
def app_with_mock_db():
    client = mongomock.MongoClient()
    app = create_app({
        "TESTING": True,
        "MONGO_CLIENT": client,
        "MONGODB_DB": "predictx_test",
    })
    with app.app_context():
        yield app


def test_startup_creates_expected_indexes(app_with_mock_db):
    assert are_indexes_ready() is True
    db = get_db()

    user_idx = db["users"].index_information()
    assert user_idx["idx_users_username_unique"]["unique"] is True
    assert user_idx["idx_users_email_unique"]["unique"] is True
    assert "idx_users_status" in user_idx

    machine_idx = db["machines"].index_information()
    assert machine_idx["idx_machines_machine_id_unique"]["unique"] is True

    pred_idx = db["predictions"].index_information()
    assert "idx_predictions_created_machine" in pred_idx
    assert "idx_predictions_machine_created" in pred_idx

    alert_idx = db["alerts"].index_information()
    assert "idx_alerts_created_at" in alert_idx

    settings_idx = db["settings"].index_information()
    assert settings_idx["idx_settings_user_id_unique"]["unique"] is True

    rt_idx = db["refresh_tokens"].index_information()
    assert rt_idx["idx_refresh_tokens_ttl"]["expireAfterSeconds"] == 0
    assert rt_idx["idx_refresh_tokens_hash_unique"]["unique"] is True


def test_require_db_raises_when_unconfigured():
    create_app({"TESTING": True, "MONGODB_URI": "", "MONGO_CLIENT": None})
    with pytest.raises(DatabaseUnavailableError):
        require_db()


def test_user_repository_crud_and_uniqueness(app_with_mock_db):
    u1 = user_repo.create_user(
        username="admin1",
        email="Admin1@Example.com",
        full_name="Admin One",
        password_hash="hash1",
        role="admin",
        status="active",
    )
    assert isinstance(u1["id"], str)
    assert "password_hash" not in u1
    assert u1["email"] == "admin1@example.com"
    assert datetime.fromisoformat(u1["created_at"]).tzinfo == timezone.utc

    with pytest.raises(DuplicateKeyError):
        user_repo.create_user(
            username="admin1",
            email="other@example.com",
            full_name="Dup",
            password_hash="hash",
        )

    with pytest.raises(DuplicateKeyError):
        user_repo.create_user(
            username="admin2",
            email="admin1@example.com",
            full_name="Dup Email",
            password_hash="hash",
        )

    u2 = user_repo.create_user(
        username="op1",
        email="op1@example.com",
        full_name="Operator One",
        password_hash="hash2",
    )
    assert u2["status"] == "pending"
    assert u2["role"] == "operator"
    assert user_repo.count_active_admins() == 1

    approved = user_repo.update_status(u2["id"], "active", approved_by=u1["id"], approved_at=utc_now())
    assert approved["status"] == "active"
    assert approved["approved_by"] == u1["id"]

    promoted = user_repo.update_role(u2["id"], "admin")
    assert promoted["role"] == "admin"
    assert user_repo.count_active_admins() == 2

    with_pw = user_repo.find_by_username("op1", include_password=True)
    assert with_pw["password_hash"] == "hash2"

    pending = user_repo.list_users(status="pending")
    assert pending == []


def test_machine_repository_crud(app_with_mock_db):
    m = machine_repo.create_machine(machine_id="M-104", name="Mixer Line 1", machine_type="Mixer")
    assert isinstance(m["id"], str)
    assert m["machine_id"] == "M-104"

    with pytest.raises(DuplicateKeyError):
        machine_repo.create_machine(machine_id="M-104", name="Duplicate", machine_type="Mixer")

    assert machine_repo.find_by_identifier(m["id"])["machine_id"] == "M-104"
    assert machine_repo.find_by_identifier("M-104")["name"] == "Mixer Line 1"

    updated = machine_repo.update_machine("M-104", {"name": "Mixer Updated"})
    assert updated["name"] == "Mixer Updated"
    assert len(machine_repo.list_machines()) == 1

    assert machine_repo.delete_machine(m["id"]) is True
    assert machine_repo.find_by_machine_id("M-104") is None


def test_prediction_and_alert_repositories(app_with_mock_db):
    t1 = utc_now() - timedelta(minutes=10)
    t2 = utc_now()

    p1 = prediction_repo.create_prediction(
        machine_id="M-101",
        input_data={"Machine_Type": "Mixer", "Temperature_C": 65.0},
        failure_probability=12.5,
        maintenance_risk="LOW",
        status="Healthy",
        top_factors=[],
        range_observations=[],
        recommendation="Continue normal monitoring",
        created_at=t1,
    )
    p2 = prediction_repo.create_prediction(
        machine_id="M-101",
        input_data={"Machine_Type": "Mixer", "Temperature_C": 95.0},
        failure_probability=91.2,
        maintenance_risk="HIGH",
        status="Critical",
        top_factors=[{"feature": "Temperature_C", "impact": 0.9}],
        range_observations=[],
        recommendation="Inspect machine immediately",
        created_at=t2,
    )

    latest = prediction_repo.get_latest_per_machine()
    assert len(latest) == 1
    assert latest[0]["id"] == p2["id"]
    assert latest[0]["status"] == "Critical"

    items, total = prediction_repo.list_predictions(filters={"machine_id": "M-101"})
    assert total == 2
    assert items[0]["id"] == p2["id"]

    a = alert_repo.create_alert(
        machine_id="M-101",
        prediction_id=p2["id"],
        severity="critical",
        title="High failure risk on M-101",
        description="Probability 91.2%",
    )
    assert a["prediction_id"] == p2["id"]
    assert a["acknowledged"] is False
    assert a["resolved"] is False

    updated_alert = alert_repo.update_alert_status(a["id"], resolved=True)
    assert updated_alert["resolved"] is True
    assert updated_alert["acknowledged"] is True

    open_alerts, open_count = alert_repo.list_alerts(resolved=False)
    assert open_count == 0
    assert open_alerts == []


def test_settings_and_refresh_token_repositories(app_with_mock_db):
    s1 = settings_repo.upsert_by_user_id("user-1", {"temperature_unit": "C", "notifications": {"email_digest": True}})
    assert s1["temperature_unit"] == "C"
    assert s1["notifications"]["critical_alerts"] is True
    assert s1["notifications"]["email_digest"] is True

    s2 = settings_repo.upsert_by_user_id("user-1", {"dashboard_refresh": 60})
    assert s2["dashboard_refresh"] == 60
    assert s2["notifications"]["email_digest"] is True

    active = refresh_token_repo.create_token(
        user_id="user-1",
        token_hash="hash-active",
        expires_at=utc_now() + timedelta(days=7),
    )
    assert refresh_token_repo.find_active_by_hash("hash-active")["id"] == active["id"]

    refresh_token_repo.create_token(
        user_id="user-1",
        token_hash="hash-expired",
        expires_at=utc_now() - timedelta(seconds=10),
    )
    assert refresh_token_repo.find_active_by_hash("hash-expired") is None

    assert refresh_token_repo.revoke_by_hash("hash-active") is True
    assert refresh_token_repo.find_active_by_hash("hash-active") is None
