"""Phase 6 tests: reports (JSON, CSV, PDF), per-user settings, and user profile."""
import csv
import io
from datetime import timedelta

import mongomock
import pytest

from app import create_app
from app.models import prediction as prediction_repo
from app.utils.helpers import utc_now
from tests.test_phase4_predictions_alerts import HIGH_SAMPLE, LOW_SAMPLE, MEDIUM_SAMPLE


@pytest.fixture()
def auth_client():
    app = create_app({
        "TESTING": True,
        "MONGO_CLIENT": mongomock.MongoClient(),
        "MONGODB_DB": "predictx_test",
        "RATELIMIT_ENABLED": False,
    })
    runner = app.test_cli_runner()
    runner.invoke(args=[
        "create-user",
        "--username", "op1",
        "--email", "op1@example.com",
        "--full-name", "Operator One",
        "--password", "Password1",
        "--role", "operator",
    ])
    runner.invoke(args=[
        "create-user",
        "--username", "op2",
        "--email", "op2@example.com",
        "--full-name", "Operator Two",
        "--password", "Password1",
        "--role", "operator",
    ])
    client = app.test_client()
    token = client.post("/api/auth/login", json={"username": "op1", "password": "Password1"}).get_json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    return app, client, headers


def test_phase6_endpoints_require_auth(auth_client):
    _, client, _ = auth_client
    assert client.get("/api/reports/summary").status_code == 401
    assert client.get("/api/reports/export?format=csv").status_code == 401
    assert client.get("/api/settings").status_code == 401
    assert client.put("/api/settings", json={}).status_code == 401
    assert client.get("/api/users/me").status_code == 401
    assert client.put("/api/users/me", json={}).status_code == 401


def test_reports_summary_csv_and_pdf(auth_client):
    app, client, headers = auth_client

    # Insert one >30-day old prediction (should be excluded from 30-day window)
    with app.app_context():
        prediction_repo.create_prediction(
            machine_id="M-OLD",
            input_data={"Machine_Type": "Mixer", "Temperature_C": 50.0, "Operational_Hours": 1000, "Vibration_mms": 5.0},
            failure_probability=10.0,
            maintenance_risk="LOW",
            status="Healthy",
            top_factors=[],
            range_observations=[],
            recommendation="Continue normal monitoring",
            created_at=utc_now() - timedelta(days=45),
        )

    client.post("/predict", json={**LOW_SAMPLE, "machine_id": "M-104"}, headers=headers)
    client.post("/predict", json={**MEDIUM_SAMPLE, "machine_id": "M-202"}, headers=headers)
    client.post("/predict", json={**HIGH_SAMPLE, "machine_id": "M-303"}, headers=headers)

    summary_res = client.get("/api/reports/summary", headers=headers)
    assert summary_res.status_code == 200
    body = summary_res.get_json()

    assert body["period_days"] == 30
    assert body["total_predictions"] == 3
    assert body["failure_predictions"] == 1
    assert body["risk_breakdown"] == {"high": 1, "medium": 1, "low": 1}

    # Machine health statistics: 4 distinct machines total (M-OLD, M-104 Healthy; M-202 At Risk; M-303 Critical)
    stats = body["machine_health_statistics"]
    assert stats["total_machines"] == 4
    assert stats["healthy"] == 2
    assert stats["healthy_share_pct"] == 50.0

    assert len(body["weekly_volume"]) == 5
    assert sum(w["total"] for w in body["weekly_volume"]) == 3
    assert len(body["results_by_category"]) == 3
    assert body["sensor_averages"]["temperature_c"] is not None
    assert "screening tool" in body["disclaimer"].lower()

    # CSV export
    csv_res = client.get("/api/reports/export?format=csv", headers=headers)
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.content_type
    rows = list(csv.reader(io.StringIO(csv_res.get_data(as_text=True))))
    assert rows[0][0] == "Predictive Maintenance Screening Report"

    # PDF export
    pdf_res = client.get("/api/reports/export?format=pdf", headers=headers)
    assert pdf_res.status_code == 200
    assert pdf_res.content_type == "application/pdf"
    pdf_bytes = pdf_res.get_data()
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500

    # Unsupported export format
    assert client.get("/api/reports/export?format=xlsx", headers=headers).status_code == 400


def test_settings_get_and_update(auth_client):
    _, client, headers = auth_client

    # Default settings
    r_get = client.get("/api/settings", headers=headers)
    assert r_get.status_code == 200
    defaults = r_get.get_json()["settings"]
    assert defaults["temperature_unit"] == "C"
    assert defaults["dashboard_refresh"] == 30
    assert defaults["notifications"]["critical_alerts"] is True

    # Invalid settings rejected
    r_bad = client.put("/api/settings", json={
        "temperature_unit": "X",
        "dashboard_refresh": 1,
        "notifications": {"critical_alerts": "yes"},
    }, headers=headers)
    assert r_bad.status_code == 400
    assert "temperature_unit" in r_bad.get_json()["errors"]
    assert "dashboard_refresh" in r_bad.get_json()["errors"]
    assert "notifications" in r_bad.get_json()["errors"]

    # Valid update & partial merge
    r_upd = client.put("/api/settings", json={
        "temperature_unit": "k",
        "dashboard_refresh": 60,
        "notifications": {"email_digest": True},
    }, headers=headers)
    assert r_upd.status_code == 200
    saved = r_upd.get_json()["settings"]
    assert saved["temperature_unit"] == "K"
    assert saved["dashboard_refresh"] == 60
    assert saved["notifications"]["email_digest"] is True
    assert saved["notifications"]["critical_alerts"] is True


def test_profile_get_and_update(auth_client):
    _, client, headers = auth_client

    me = client.get("/api/users/me", headers=headers)
    assert me.status_code == 200
    assert me.get_json()["user"]["username"] == "op1"
    assert me.get_json()["user"]["role"] == "operator"

    # Role escalation blocked
    esc = client.put("/api/users/me", json={"role": "admin"}, headers=headers)
    assert esc.status_code == 403

    # Duplicate email blocked
    dup = client.put("/api/users/me", json={"email": "op2@example.com"}, headers=headers)
    assert dup.status_code == 409

    # Valid update
    upd = client.put("/api/users/me", json={
        "full_name": "Operator One Updated",
        "email": "op1_new@example.com",
        "role": "operator",
    }, headers=headers)
    assert upd.status_code == 200
    user = upd.get_json()["user"]
    assert user["full_name"] == "Operator One Updated"
    assert user["email"] == "op1_new@example.com"
    assert user["role"] == "operator"
