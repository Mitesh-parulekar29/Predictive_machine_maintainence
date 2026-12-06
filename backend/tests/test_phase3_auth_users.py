"""Phase 3 tests: registration, login order, JWT refresh/logout, RBAC, admin actions, CLI, and rate limits."""
import mongomock
import pytest

from app import create_app
from app.extensions import get_db
from app.services.auth_service import hash_token
from app.services.user_service import UserActionError, change_user_role, disable_user


@pytest.fixture()
def app():
    application = create_app({
        "TESTING": True,
        "MONGO_CLIENT": mongomock.MongoClient(),
        "MONGODB_DB": "predictx_test",
        "RATELIMIT_ENABLED": False,
        "JWT_COOKIE_SECURE": False,
    })
    yield application


@pytest.fixture()
def client(app):
    return app.test_client()


def _create_admin_via_cli(app, username="admin1", email="admin1@example.com", password="Password1"):
    runner = app.test_cli_runner()
    res = runner.invoke(
        args=[
            "create-user",
            "--username", username,
            "--email", email,
            "--full-name", "Admin User",
            "--password", password,
            "--role", "admin",
        ]
    )
    assert res.exit_code == 0, res.output
    return res


def _login(client, username, password):
    return client.post("/api/auth/login", json={"username": username, "password": password})


def test_cli_create_admin_and_login_flow(app, client):
    res = _create_admin_via_cli(app)
    assert "Created active admin user 'admin1'" in res.output

    login_res = _login(client, "admin1", "Password1")
    assert login_res.status_code == 200
    body = login_res.get_json()
    assert "access_token" in body
    assert "refresh_token" not in body
    assert body["user"]["role"] == "admin"
    assert body["user"]["status"] == "active"

    set_cookie = login_res.headers.get("Set-Cookie", "")
    assert "refresh_token_cookie=" in set_cookie
    assert "HttpOnly" in set_cookie


def test_public_registration_validation_and_uniqueness(app, client):
    # Invalid fields rejected
    bad = client.post("/api/auth/register", json={
        "full_name": "",
        "username": "a!",
        "email": "not-an-email",
        "password": "short",
        "confirm_password": "different",
    })
    assert bad.status_code == 400
    errors = bad.get_json()["errors"]
    assert "full_name" in errors
    assert "username" in errors
    assert "email" in errors
    assert "password" in errors
    assert "confirm_password" in errors

    # Valid registration ignores attempted role/status escalation and does not log in
    ok = client.post("/api/auth/register", json={
        "full_name": "Jane Operator",
        "username": "jane_op",
        "email": "Jane@Factory.com",
        "password": "Password1",
        "confirm_password": "Password1",
        "role": "admin",
        "status": "active",
    })
    assert ok.status_code == 201
    ok_body = ok.get_json()
    assert ok_body["user"]["role"] == "operator"
    assert ok_body["user"]["status"] == "pending"
    assert "access_token" not in ok_body
    assert "Set-Cookie" not in ok.headers

    # Duplicate username rejected with field-level error
    dup_user = client.post("/api/auth/register", json={
        "full_name": "Another User",
        "username": "jane_op",
        "email": "other@factory.com",
        "password": "Password1",
    })
    assert dup_user.status_code == 409
    assert dup_user.get_json()["errors"]["username"] == "Username already taken"

    # Duplicate email rejected with field-level error
    dup_email = client.post("/api/auth/register", json={
        "full_name": "Another User",
        "username": "another_op",
        "email": "jane@factory.com",
        "password": "Password1",
    })
    assert dup_email.status_code == 409
    assert dup_email.get_json()["errors"]["email"] == "Email already registered"


def test_pending_and_disabled_login_rules_and_wrong_password_obscurity(app, client):
    _create_admin_via_cli(app)
    client.post("/api/auth/register", json={
        "full_name": "Pending Op",
        "username": "pending_op",
        "email": "pending@factory.com",
        "password": "Password1",
    })

    # Wrong password on pending account MUST NOT reveal pending status
    wrong_pw = _login(client, "pending_op", "WrongPass1")
    assert wrong_pw.status_code == 401
    assert wrong_pw.get_json()["error"] == "Invalid username or password"

    # Correct password on pending account reveals pending message
    right_pw = _login(client, "pending_op", "Password1")
    assert right_pw.status_code == 403
    assert "pending" in right_pw.get_json()["error"].lower()

    # Admin approves, then disables
    admin_token = _login(client, "admin1", "Password1").get_json()["access_token"]
    headers = {"Authorization": f"Bearer {admin_token}"}
    pending_list = client.get("/api/users?status=pending", headers=headers).get_json()["users"]
    op_id = pending_list[0]["id"]

    assert client.post(f"/api/users/{op_id}/approve", headers=headers).status_code == 200
    assert _login(client, "pending_op", "Password1").status_code == 200

    assert client.post(f"/api/users/{op_id}/disable", headers=headers).status_code == 200

    # Wrong password on disabled account MUST NOT reveal disabled status
    wrong_disabled = _login(client, "pending_op", "WrongPass1")
    assert wrong_disabled.status_code == 401
    assert wrong_disabled.get_json()["error"] == "Invalid username or password"

    # Correct password on disabled account reveals disabled message
    right_disabled = _login(client, "pending_op", "Password1")
    assert right_disabled.status_code == 403
    assert "disabled" in right_disabled.get_json()["error"].lower()

    # Re-enable works
    assert client.post(f"/api/users/{op_id}/enable", headers=headers).status_code == 200
    assert _login(client, "pending_op", "Password1").status_code == 200


def test_jwt_protection_refresh_and_logout_revocation(app, client):
    _create_admin_via_cli(app)

    # All protected endpoints require auth
    assert client.get("/").status_code == 401
    assert client.post("/predict", json={}).status_code == 401
    assert client.get("/api/users").status_code == 401
    assert client.post("/api/auth/refresh").status_code == 401
    assert client.post("/api/auth/logout").status_code == 401

    login_res = _login(client, "admin1", "Password1")
    access_token = login_res.get_json()["access_token"]

    # Root protected route now succeeds with access token
    assert client.get("/", headers={"Authorization": f"Bearer {access_token}"}).status_code == 200

    # Refresh succeeds using httpOnly cookie
    refresh_res = client.post("/api/auth/refresh")
    assert refresh_res.status_code == 200
    assert "access_token" in refresh_res.get_json()

    # Verify token stored hashed in MongoDB
    with app.app_context():
        db = get_db()
        stored = list(db["refresh_tokens"].find({}))
        assert len(stored) == 1
        assert stored[0]["revoked"] is False

    # Logout revokes token in MongoDB and blocks subsequent refresh
    logout_res = client.post("/api/auth/logout")
    assert logout_res.status_code == 200

    with app.app_context():
        db = get_db()
        stored = list(db["refresh_tokens"].find({}))
        assert stored[0]["revoked"] is True

    assert client.post("/api/auth/refresh").status_code == 401


def test_rbac_and_last_admin_protection(app, client):
    _create_admin_via_cli(app, username="admin1", email="admin1@example.com")
    client.post("/api/auth/register", json={
        "full_name": "Op User",
        "username": "op_user",
        "email": "op@example.com",
        "password": "Password1",
    })

    admin_token = _login(client, "admin1", "Password1").get_json()["access_token"]
    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    users = client.get("/api/users", headers=admin_headers).get_json()["users"]
    admin_id = next(u["id"] for u in users if u["username"] == "admin1")
    op_id = next(u["id"] for u in users if u["username"] == "op_user")

    client.post(f"/api/users/{op_id}/approve", headers=admin_headers)
    op_token = _login(client, "op_user", "Password1").get_json()["access_token"]
    op_headers = {"Authorization": f"Bearer {op_token}"}

    # Operator gets 403 on all admin routes
    assert client.get("/api/users", headers=op_headers).status_code == 403
    assert client.post(f"/api/users/{admin_id}/disable", headers=op_headers).status_code == 403
    assert client.put(f"/api/users/{op_id}/role", json={"role": "admin"}, headers=op_headers).status_code == 403

    # Admin cannot disable or demote self
    assert client.post(f"/api/users/{admin_id}/disable", headers=admin_headers).status_code == 400
    assert client.put(f"/api/users/{admin_id}/role", json={"role": "operator"}, headers=admin_headers).status_code == 400

    # Last active admin protection at service level too
    with app.app_context():
        with pytest.raises(UserActionError, match="last active admin"):
            disable_user(admin_id, "other-admin-id")
        with pytest.raises(UserActionError, match="last active admin"):
            change_user_role(admin_id, "operator", "other-admin-id")

    # Promote op_user to admin, then demote back succeeds while 2 admins exist
    promote = client.put(f"/api/users/{op_id}/role", json={"role": "admin"}, headers=admin_headers)
    assert promote.status_code == 200
    assert promote.get_json()["user"]["role"] == "admin"

    demote = client.put(f"/api/users/{op_id}/role", json={"role": "operator"}, headers=admin_headers)
    assert demote.status_code == 200
    assert demote.get_json()["user"]["role"] == "operator"


def test_rate_limits_on_login_and_register():
    app = create_app({
        "TESTING": True,
        "MONGO_CLIENT": mongomock.MongoClient(),
        "MONGODB_DB": "predictx_ratelimit_test",
        "RATELIMIT_ENABLED": True,
        "RATELIMIT_STORAGE_URI": "memory://",
    })
    client = app.test_client()

    # Login limit: 10 per minute -> 11th returns 429
    for i in range(10):
        res = client.post("/api/auth/login", json={"username": "nobody", "password": "Password1"})
        assert res.status_code == 401
    limited_login = client.post("/api/auth/login", json={"username": "nobody", "password": "Password1"})
    assert limited_login.status_code == 429

    # Register limit: 5 per hour -> 6th returns 429
    for i in range(5):
        res = client.post("/api/auth/register", json={
            "full_name": f"User {i}",
            "username": f"user_{i}",
            "email": f"user_{i}@example.com",
            "password": "Password1",
        })
        assert res.status_code == 201
    limited_reg = client.post("/api/auth/register", json={
        "full_name": "User 6",
        "username": "user_6",
        "email": "user_6@example.com",
        "password": "Password1",
    })
    assert limited_reg.status_code == 429
