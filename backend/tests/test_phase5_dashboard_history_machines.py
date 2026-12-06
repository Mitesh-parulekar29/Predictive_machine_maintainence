"""Phase 5 tests: dashboard, prediction history (filters/sort/pagination/CSV), and machines CRUD."""
import csv
import io

import mongomock
import pytest

from app import create_app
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
    client = app.test_client()
    token = client.post("/api/auth/login", json={"username": "op1", "password": "Password1"}).get_json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    return app, client, headers


def test_phase5_endpoints_require_auth(auth_client):
    _, client, _ = auth_client
    assert client.get("/api/dashboard").status_code == 401
    assert client.get("/api/history").status_code == 401
    assert client.get("/api/machines").status_code == 401
    assert client.post("/api/machines", json={}).status_code == 401


def test_machines_crud_and_validation(auth_client):
    _, client, headers = auth_client

    # Invalid machine_type rejected
    bad = client.post("/api/machines", json={
        "machine_id": "M-104",
        "name": "Line 1 Mixer",
        "machine_type": "Invalid_Type",
    }, headers=headers)
    assert bad.status_code == 400
    assert "machine_type" in bad.get_json()["errors"]

    # Create valid machine (case-insensitive machine_type normalized)
    c1 = client.post("/api/machines", json={
        "machine_id": "M-104",
        "name": "Line 1 Mixer",
        "machine_type": "mixer",
    }, headers=headers)
    assert c1.status_code == 201
    m1 = c1.get_json()["machine"]
    assert m1["machine_id"] == "M-104"
    assert m1["machine_type"] == "Mixer"

    # Duplicate machine_id rejected with 409
    dup = client.post("/api/machines", json={
        "machine_id": "M-104",
        "name": "Dup",
        "machine_type": "Mixer",
    }, headers=headers)
    assert dup.status_code == 409

    # List & get by machine_id and ObjectId
    listed = client.get("/api/machines", headers=headers).get_json()
    assert listed["total"] == 1
    assert client.get("/api/machines/M-104", headers=headers).status_code == 200
    assert client.get(f"/api/machines/{m1['id']}", headers=headers).status_code == 200

    # Update
    upd = client.put("/api/machines/M-104", json={"name": "Line 1 Mixer Upgraded"}, headers=headers)
    assert upd.status_code == 200
    assert upd.get_json()["machine"]["name"] == "Line 1 Mixer Upgraded"

    # Delete
    assert client.delete("/api/machines/M-104", headers=headers).status_code == 200
    assert client.get("/api/machines/M-104", headers=headers).status_code == 404


def test_dashboard_uses_latest_predictions_per_machine(auth_client):
    _, client, headers = auth_client

    client.post("/api/machines", json={"machine_id": "M-104", "name": "Mixer 1", "machine_type": "Mixer"}, headers=headers)
    client.post("/api/machines", json={"machine_id": "M-202", "name": "Forklift 2", "machine_type": "Forklift_Electric"}, headers=headers)

    # First prediction for M-104 is LOW (Healthy), M-202 is MEDIUM (At Risk)
    client.post("/predict", json={**LOW_SAMPLE, "machine_id": "M-104"}, headers=headers)
    client.post("/predict", json={**MEDIUM_SAMPLE, "machine_id": "M-202"}, headers=headers)

    d1 = client.get("/api/dashboard", headers=headers).get_json()
    assert d1["health_counts"] == {"healthy": 1, "at_risk": 1, "critical": 0}
    assert d1["predicted_failures"] == 0
    assert d1["total_registered_machines"] == 2
    assert d1["monitored_machines"] == 2
    assert d1["open_alerts"] == 1
    assert len(d1["recent_activity"]) == 2

    # Newer prediction for M-104 is HIGH (Critical) -> M-104 transitions from Healthy to Critical
    client.post("/predict", json={**HIGH_SAMPLE, "machine_id": "M-104"}, headers=headers)

    d2 = client.get("/api/dashboard", headers=headers).get_json()
    assert d2["health_counts"] == {"healthy": 0, "at_risk": 1, "critical": 1}
    assert d2["predicted_failures"] == 1
    assert d2["total_predictions"] == 3
    assert d2["open_alerts"] == 2


def test_history_filtering_sorting_pagination_detail_and_csv(auth_client):
    _, client, headers = auth_client

    p_low = client.post("/predict", json={**LOW_SAMPLE, "machine_id": "M-104"}, headers=headers).get_json()
    client.post("/predict", json={**MEDIUM_SAMPLE, "machine_id": "M-202"}, headers=headers)
    client.post("/predict", json={**HIGH_SAMPLE, "machine_id": "M-303"}, headers=headers)

    # Filter by machine_id
    by_machine = client.get("/api/history?machine_id=M-104", headers=headers).get_json()
    assert by_machine["total"] == 1
    assert by_machine["predictions"][0]["machine_id"] == "M-104"

    # Filter by risk & result
    by_risk = client.get("/api/history?risk=HIGH", headers=headers).get_json()
    assert by_risk["total"] == 1
    assert by_risk["predictions"][0]["status"] == "Critical"

    by_result = client.get("/api/history?result=At+Risk", headers=headers).get_json()
    assert by_result["total"] == 1
    assert by_result["predictions"][0]["maintenance_risk"] == "MEDIUM"

    # Sort ascending by failure_probability + pagination
    sorted_p1 = client.get("/api/history?sort_by=failure_probability&sort_order=asc&page=1&limit=2", headers=headers).get_json()
    assert sorted_p1["total"] == 3
    assert len(sorted_p1["predictions"]) == 2
    assert sorted_p1["predictions"][0]["failure_probability"] <= sorted_p1["predictions"][1]["failure_probability"]

    # Date range filter (invalid date returns 400)
    assert client.get("/api/history?start_date=not-a-date", headers=headers).status_code == 400
    today_str = p_low["created_at"][:10]
    by_date = client.get(f"/api/history?start_date={today_str}&end_date={today_str}", headers=headers).get_json()
    assert by_date["total"] == 3

    # CSV export
    csv_res = client.get("/api/history?format=csv&sort_by=failure_probability&sort_order=asc", headers=headers)
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.content_type
    rows = list(csv.reader(io.StringIO(csv_res.get_data(as_text=True))))
    assert rows[0][0] == "id"
    assert len(rows) == 4  # header + 3 predictions

    # Full detail endpoint
    detail = client.get(f"/api/history/{p_low['prediction_id']}", headers=headers)
    assert detail.status_code == 200
    pred_doc = detail.get_json()["prediction"]
    assert pred_doc["id"] == p_low["prediction_id"]
    assert pred_doc["input"]["Machine_Type"] == "Mixer"

    assert client.get("/api/history/000000000000000000000000", headers=headers).status_code == 404
