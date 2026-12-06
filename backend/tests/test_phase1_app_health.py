"""Phase 1 tests: config, extensions, create_app, model_loader, CORS, and /api/health."""
import mongomock

from app import create_app
from app.ml.model_loader import get_model, is_model_loaded


def test_health_with_connected_mock_db():
    app = create_app({
        "TESTING": True,
        "MONGO_CLIENT": mongomock.MongoClient(),
        "MONGODB_DB": "predictx_test",
    })
    client = app.test_client()

    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.get_json()
    assert body["status"] == "ok"
    assert body["api"] == "running"
    assert body["database"]["connected"] is True
    assert body["database"]["status"] == "connected"
    assert body["database"]["database"] == "predictx_test"
    assert body["model"]["loaded"] is True
    assert body["model"]["dataset"] == "factory_sensor_simulator_2040.csv"
    assert body["model"]["feature_count"] == 51
    assert body["model"]["thresholds"] == {"high": 0.85, "medium": 0.67}


def test_health_when_db_unconfigured_api_still_starts():
    app = create_app({
        "TESTING": True,
        "MONGODB_URI": "",
        "MONGO_CLIENT": None,
    })
    client = app.test_client()

    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.get_json()
    assert body["status"] == "degraded"
    assert body["database"]["connected"] is False
    assert body["database"]["status"] == "unavailable"
    assert body["model"]["loaded"] is True


def test_health_when_db_unreachable_does_not_crash_or_leak_uri():
    secret_uri = "mongodb://user:supersecret@127.0.0.1:1/?serverSelectionTimeoutMS=100"
    app = create_app({
        "TESTING": True,
        "MONGODB_URI": secret_uri,
        "MONGO_CONNECT_TIMEOUT_MS": 100,
        "MONGO_CLIENT": None,
    })
    client = app.test_client()

    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.get_json()
    assert body["status"] == "degraded"
    assert body["database"]["connected"] is False
    assert "supersecret" not in str(body)


def test_cors_allows_vite_origin_only():
    app = create_app({
        "TESTING": True,
        "MONGO_CLIENT": mongomock.MongoClient(),
    })
    client = app.test_client()

    allowed = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert allowed.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"
    assert allowed.headers.get("Access-Control-Allow-Credentials") == "true"

    blocked = client.get("/api/health", headers={"Origin": "http://evil.example"})
    assert blocked.headers.get("Access-Control-Allow-Origin") is None


def test_model_loaded_once_at_startup():
    app1 = create_app({"TESTING": True, "MONGO_CLIENT": mongomock.MongoClient()})
    m1 = get_model()
    app2 = create_app({"TESTING": True, "MONGO_CLIENT": mongomock.MongoClient()})
    m2 = get_model()
    assert is_model_loaded() is True
    assert m1 is m2
    assert app1.extensions["maintenance_model"] is app2.extensions["maintenance_model"]
