"""Flask application factory and CLI registration."""
from typing import Any, Dict, Optional

import click
from flask import Flask, jsonify
from pymongo.errors import PyMongoError
from werkzeug.exceptions import HTTPException

from app.config import Config
from app.extensions import cors, init_mongo, jwt, limiter
from app.ml.model_loader import load_model
from app.routes import register_routes
from app.services.auth_service import AuthValidationError
from app.services.user_service import UserActionError, create_cli_user
from app.utils.helpers import DatabaseUnavailableError


def _register_error_handlers(app: Flask) -> None:
    @app.errorhandler(DatabaseUnavailableError)
    def handle_db_unavailable(err):
        return jsonify({"error": "Database unavailable", "details": str(err)}), 503

    @app.errorhandler(PyMongoError)
    def handle_pymongo_error(err):
        app.logger.exception("MongoDB operation failed")
        return jsonify({"error": "Database unavailable", "details": "Database operation failed"}), 503

    @app.errorhandler(404)
    def handle_not_found(err):
        return jsonify({"error": "Endpoint not found"}), 404

    @app.errorhandler(405)
    def handle_method_not_allowed(err):
        return jsonify({"error": "Method not allowed"}), 405

    @app.errorhandler(429)
    def handle_rate_limit(err):
        return jsonify({"error": "Too many requests", "details": str(err.description)}), 429

    @app.errorhandler(500)
    def handle_internal_error(err):
        app.logger.exception("Unhandled server error")
        return jsonify({"error": "Internal server error"}), 500

    @app.errorhandler(HTTPException)
    def handle_http_exception(err):
        return jsonify({"error": err.name, "details": err.description}), err.code

    @jwt.unauthorized_loader
    def handle_missing_token(reason):
        return jsonify({"error": "Authentication required", "details": reason}), 401

    @jwt.invalid_token_loader
    def handle_invalid_token(reason):
        return jsonify({"error": "Invalid token", "details": reason}), 401

    @jwt.expired_token_loader
    def handle_expired_token(jwt_header, jwt_payload):
        return jsonify({"error": "Token has expired"}), 401

    @jwt.revoked_token_loader
    def handle_revoked_token(jwt_header, jwt_payload):
        return jsonify({"error": "Token has been revoked"}), 401


def _register_cli(app: Flask) -> None:
    @app.cli.command("create-user")
    @click.option("--username", prompt=True, help="Username (3-30 alphanumeric/underscore chars).")
    @click.option("--email", prompt=True, help="Email address.")
    @click.option("--full-name", prompt="Full name", help="Full name of the user.")
    @click.option("--password", prompt=True, hide_input=True, confirmation_prompt=True, help="Password (min 8 chars, letter + digit).")
    @click.option("--role", type=click.Choice(["admin", "operator"]), default="operator", show_default=True, help="Account role.")
    def create_user_cmd(username: str, email: str, full_name: str, password: str, role: str):
        """Create an active user account from the CLI."""
        try:
            user = create_cli_user(
                username=username,
                email=email,
                full_name=full_name,
                password=password,
                role=role,
            )
        except AuthValidationError as err:
            raise click.ClickException(f"Validation failed: {err.errors}")
        except UserActionError as err:
            raise click.ClickException(err.message)
        except DatabaseUnavailableError as err:
            raise click.ClickException(str(err))

        click.echo(f"Created active {user['role']} user '{user['username']}' (id={user['id']})")


def create_app(config_overrides: Optional[Dict[str, Any]] = None) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)
    app.config.from_object(Config)

    if config_overrides:
        app.config.update(config_overrides)

    if not app.config.get("JWT_SECRET_KEY"):
        if app.config.get("TESTING"):
            app.config["JWT_SECRET_KEY"] = "test-jwt-secret-key-not-for-production"
        else:
            raise RuntimeError("JWT_SECRET_KEY environment variable must be set")

    cors.init_app(
        app,
        resources={r"/*": {"origins": app.config["CORS_ORIGINS"]}},
        supports_credentials=True,
    )
    jwt.init_app(app)
    limiter.init_app(app)

    init_mongo(app)
    load_model(app=app, models_dir=app.config.get("MODELS_DIR"))
    register_routes(app)
    _register_error_handlers(app)
    _register_cli(app)

    return app
