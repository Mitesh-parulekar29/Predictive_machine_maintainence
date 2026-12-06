"""HTTP routes for machine inventory endpoints."""
from flask import Blueprint

from app.controllers import machine_controller
from app.services.user_service import active_user_required

machine_bp = Blueprint("machines", __name__, url_prefix="/api/machines")


@machine_bp.route("", methods=["GET"])
@active_user_required
def list_machines():
    return machine_controller.list_machines()


@machine_bp.route("", methods=["POST"])
@active_user_required
def create_machine():
    return machine_controller.create_machine()


@machine_bp.route("/<identifier>", methods=["GET"])
@active_user_required
def get_machine(identifier):
    return machine_controller.get_machine(identifier)


@machine_bp.route("/<identifier>", methods=["PUT"])
@active_user_required
def update_machine(identifier):
    return machine_controller.update_machine(identifier)


@machine_bp.route("/<identifier>", methods=["DELETE"])
@active_user_required
def delete_machine(identifier):
    return machine_controller.delete_machine(identifier)
