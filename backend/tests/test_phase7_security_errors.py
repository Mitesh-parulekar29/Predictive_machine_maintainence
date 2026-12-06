"""Phase 7 tests: global security audit, JSON error handlers, and mid-flight DB outage."""
import mongomock
import pytest
from pymongo.errors import ConnectionFailure

from app import create_app


@pytest.fixture()
def app():
    return create_app({
        "TESTING": True,
        "MONGO_CLIENT": mongomock.MongoClient(),
        "MONGODB_DB": "predictx_test",
        "RATELIMIT_ENABLED": False,
    })


def test_every_non_public_route_requires_auth(app):
    client = app.test_client()
    public_routes = {"/api/health", "/api/auth/login", "/api/auth/register"}

    for rule in app.url_map.iter_rules():
        if rule.endpoint == "static" or rule.rule in public_routes:
            continue
        path = rule.rule
        for arg in rule.arguments:
            path = path.replace(f"<{arg}>", "000000000000000000000000")

        for method in sorted(rule.methods - {"HEAD", "OPTIONS"}):
            res = client.open(path, method=method, json={})
            assert res.status_code == 401, f"Expected 401 for {method} {rule.rule}, got {res.status_code}"


def test_json_error_handlers_for_404_405_and_midflight_db_outage(app, monkeypatch):
    client = app.test_client()

    r404 = client.get("/api/nonexistent-endpoint")
    assert r404.status_code == 404
    assert r404.get_json()["error"] == "Endpoint not found"

    r405 = client.delete("/api/health")
    assert r405.status_code == 405
    assert r405.get_json()["error"] == "Method not allowed"

    # Simulate PyMongoError raised mid-flight during login
    from app.models import user as user_repo

    def fail_find(*args, **kwargs):
        raise ConnectionFailure("Atlas primary unreachable")

    monkeypatch.setattr(user_repo, "find_by_username", fail_find)
    r503 = client.post("/api/auth/login", json={"username": "admin", "password": "Password1"})
    assert r503.status_code == 503
    assert r503.get_json()["error"] == "Database unavailable"
    assert "Atlas primary unreachable" not in str(r503.get_json())


def test_password_hash_never_exposed_in_responses(app):
    runner = app.test_cli_runner()
    runner.invoke(args=[
        "create-user",
        "--username", "admin1",
        "--email", "admin1@example.com",
        "--full-name", "Admin One",
        "--password", "Password1",
        "--role", "admin",
    ])
    client = app.test_client()

    reg = client.post("/api/auth/register", json={
        "full_name": "Op One",
        "username": "op1",
        "email": "op1@example.com",
        "password": "Password1",
    })
    assert "password_hash" not in reg.get_data(as_text=True)

    login = client.post("/api/auth/login", json={"username": "admin1", "password": "Password1"})
    assert "password_hash" not in login.get_data(as_text=True)
    headers = {"Authorization": f"Bearer {login.get_json()['access_token']}"}

    assert "password_hash" not in client.get("/api/users", headers=headers).get_data(as_text=True)
    assert "password_hash" not in client.get("/api/users/me", headers=headers).get_data(as_text=True)
