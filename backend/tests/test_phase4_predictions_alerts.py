"""Phase 4 tests: JWT-protected /predict, range_observations, screening safety, DB storage, and alerts."""
import mongomock
import pytest

from app import create_app
from app.extensions import get_db

LOW_SAMPLE = {
    "machine_id": "M-104",
    "Machine_Type": "Mixer",
    "Installation_Year": 2015,
    "Operational_Hours": 60000,
    "Temperature_C": 65.0,
    "Vibration_mms": 12.0,
    "Sound_dB": 80.0,
    "Oil_Level_pct": 60.0,
    "Coolant_Level_pct": 55.0,
    "Power_Consumption_kW": 150.0,
    "Last_Maintenance_Days_Ago": 100,
    "Maintenance_History_Count": 4,
    "Failure_History_Count": 2,
    "AI_Supervision": True,
    "Error_Codes_Last_30_Days": 3,
    "AI_Override_Events": 1,
}

MEDIUM_SAMPLE = {
    "machine_id": "M-202",
    "Machine_Type": "Forklift_Electric",
    "Installation_Year": 2031,
    "Operational_Hours": 85272,
    "Temperature_C": 89.94,
    "Vibration_mms": 22.25,
    "Sound_dB": 62.79,
    "Oil_Level_pct": 83.76,
    "Coolant_Level_pct": 74.94,
    "Power_Consumption_kW": 89.5,
    "Last_Maintenance_Days_Ago": 339,
    "Maintenance_History_Count": 12,
    "Failure_History_Count": 0,
    "Error_Codes_Last_30_Days": 4,
    "AI_Override_Events": 0,
    "AI_Supervision": False,
}

HIGH_SAMPLE = {
    "machine_id": "M-303",
    "Machine_Type": "3D_Printer",
    "Installation_Year": 2023,
    "Operational_Hours": 94419,
    "Temperature_C": 44.17,
    "Vibration_mms": 15.19,
    "Sound_dB": 64.54,
    "Oil_Level_pct": 54.29,
    "Coolant_Level_pct": 64.26,
    "Power_Consumption_kW": 172.56,
    "Last_Maintenance_Days_Ago": 348,
    "Maintenance_History_Count": 5,
    "Failure_History_Count": 1,
    "Error_Codes_Last_30_Days": 2,
    "AI_Override_Events": 0,
    "AI_Supervision": False,
}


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


def _assert_screening_language_safe(text: str):
    lowered = text.lower()
    assert "will fail" not in lowered


def test_predict_requires_auth(auth_client):
    _, client, _ = auth_client
    assert client.post("/predict", json=LOW_SAMPLE).status_code == 401
    assert client.get("/api/alerts").status_code == 401


def test_low_prediction_persists_without_alert(auth_client):
    app, client, headers = auth_client
    res = client.post("/predict", json=LOW_SAMPLE, headers=headers)
    assert res.status_code == 200
    body = res.get_json()

    assert body["success"] is True
    assert body["machine_id"] == "M-104"
    assert body["maintenance_risk"] == "LOW"
    assert body["status"] == "Healthy"
    assert isinstance(body["failure_probability"], float)
    assert isinstance(body["top_factors"], list)
    assert body["range_observations"] == []
    assert body["screening_tool"] is True
    assert "screening tool" in body["disclaimer"].lower()
    _assert_screening_language_safe(body["recommendation"])
    assert body["alert_id"] is None

    with app.app_context():
        db = get_db()
        assert db["predictions"].count_documents({"machine_id": "M-104"}) == 1
        assert db["alerts"].count_documents({}) == 0


def test_medium_and_high_predictions_create_alerts(auth_client):
    app, client, headers = auth_client

    med_res = client.post("/predict", json=MEDIUM_SAMPLE, headers=headers)
    assert med_res.status_code == 200
    med = med_res.get_json()
    assert med["maintenance_risk"] == "MEDIUM"
    assert med["status"] == "At Risk"
    assert med["alert_id"] is not None
    _assert_screening_language_safe(med["recommendation"])

    high_res = client.post("/predict", json=HIGH_SAMPLE, headers=headers)
    assert high_res.status_code == 200
    high = high_res.get_json()
    assert high["maintenance_risk"] == "HIGH"
    assert high["status"] == "Critical"
    assert high["alert_id"] is not None
    _assert_screening_language_safe(high["recommendation"])

    with app.app_context():
        db = get_db()
        alerts = list(db["alerts"].find({}))
        assert len(alerts) == 2
        severities = {a["machine_id"]: a["severity"] for a in alerts}
        assert severities == {"M-202": "warning", "M-303": "critical"}
        for alert in alerts:
            _assert_screening_language_safe(alert["title"])
            _assert_screening_language_safe(alert["description"])


def test_range_observations_flagged_when_outside_training_bounds(auth_client):
    _, client, headers = auth_client
    edge_reading = {
        **LOW_SAMPLE,
        "Temperature_C": 125.0,          # > training max (123.53), within REQUIRED_NUMERIC (127.4)
        "Power_Consumption_kW": 520.0,   # > training max (510.7), within REQUIRED_NUMERIC (544.3)
    }
    res = client.post("/predict", json=edge_reading, headers=headers)
    assert res.status_code == 200
    obs = res.get_json()["range_observations"]
    flagged_features = {o["feature"]: o for o in obs}
    assert "Temperature_C" in flagged_features
    assert flagged_features["Temperature_C"]["direction"] == "above"
    assert "Power_Consumption_kW" in flagged_features
    assert flagged_features["Power_Consumption_kW"]["direction"] == "above"


def test_invalid_inputs_rejected_without_storing(auth_client):
    app, client, headers = auth_client

    bad_temp = {**LOW_SAMPLE, "Temperature_C": 999}
    r1 = client.post("/predict", json=bad_temp, headers=headers)
    assert r1.status_code == 400
    assert "details" in r1.get_json()

    bad_machine = {**LOW_SAMPLE, "machine_id": "   "}
    r2 = client.post("/predict", json=bad_machine, headers=headers)
    assert r2.status_code == 400

    with app.app_context():
        assert get_db()["predictions"].count_documents({}) == 0


def test_alerts_list_filter_and_update(auth_client):
    _, client, headers = auth_client
    client.post("/predict", json=MEDIUM_SAMPLE, headers=headers)
    high = client.post("/predict", json=HIGH_SAMPLE, headers=headers).get_json()
    high_alert_id = high["alert_id"]

    all_alerts = client.get("/api/alerts", headers=headers)
    assert all_alerts.status_code == 200
    assert all_alerts.get_json()["total"] == 2

    ack_res = client.put(
        f"/api/alerts/{high_alert_id}",
        json={"acknowledged": True},
        headers=headers,
    )
    assert ack_res.status_code == 200
    assert ack_res.get_json()["alert"]["acknowledged"] is True
    assert ack_res.get_json()["alert"]["resolved"] is False

    unack = client.get("/api/alerts?acknowledged=false", headers=headers).get_json()
    assert unack["total"] == 1
    assert unack["alerts"][0]["machine_id"] == "M-202"

    resolve_res = client.put(
        f"/api/alerts/{high_alert_id}",
        json={"resolved": True},
        headers=headers,
    )
    assert resolve_res.status_code == 200
    assert resolve_res.get_json()["alert"]["resolved"] is True

    unresolved = client.get("/api/alerts?resolved=false", headers=headers).get_json()
    assert unresolved["total"] == 1

    assert client.put("/api/alerts/000000000000000000000000", json={"resolved": True}, headers=headers).status_code == 404
    assert client.put(f"/api/alerts/{high_alert_id}", json={}, headers=headers).status_code == 400
