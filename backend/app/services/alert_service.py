"""Alert creation and alert management business logic."""
from typing import Any, Dict, Optional, Tuple

from app.models import alert as alert_repo

RISK_TO_SEVERITY: Dict[str, str] = {
    "HIGH": "critical",
    "MEDIUM": "warning",
}


class AlertError(Exception):
    """Raised when an alert lookup or update fails."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def create_alert_for_prediction(
    *,
    machine_id: str,
    prediction_id: str,
    maintenance_risk: str,
    failure_probability: float,
    recommendation: str,
) -> Optional[Dict[str, Any]]:
    """Create an alert record when prediction risk is HIGH or MEDIUM."""
    severity = RISK_TO_SEVERITY.get(maintenance_risk)
    if severity is None:
        return None

    label = "Critical" if severity == "critical" else "Warning"
    title = f"{label}: {maintenance_risk} screening risk on {machine_id}"
    description = (
        f"Screening failure probability {failure_probability}% ({maintenance_risk} risk). "
        f"{recommendation}"
    )
    return alert_repo.create_alert(
        machine_id=machine_id,
        prediction_id=prediction_id,
        severity=severity,
        title=title,
        description=description,
    )


def list_alerts(
    *,
    acknowledged: Optional[bool] = None,
    resolved: Optional[bool] = None,
    machine_id: Optional[str] = None,
    page: int = 1,
    limit: int = 50,
) -> Tuple[list[Dict[str, Any]], int]:
    """List alerts with pagination and filters."""
    page = max(1, page)
    limit = min(max(1, limit), 100)
    skip = (page - 1) * limit
    return alert_repo.list_alerts(
        acknowledged=acknowledged,
        resolved=resolved,
        machine_id=machine_id,
        skip=skip,
        limit=limit,
    )


def update_alert(
    alert_id: str,
    *,
    acknowledged: Optional[bool] = None,
    resolved: Optional[bool] = None,
    actor_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Acknowledge or resolve an existing alert."""
    if acknowledged is None and resolved is None:
        raise AlertError("Provide at least one of 'acknowledged' or 'resolved'", 400)
    if acknowledged is not None and not isinstance(acknowledged, bool):
        raise AlertError("'acknowledged' must be a boolean", 400)
    if resolved is not None and not isinstance(resolved, bool):
        raise AlertError("'resolved' must be a boolean", 400)

    updated = alert_repo.update_alert_status(
        alert_id,
        acknowledged=acknowledged,
        resolved=resolved,
        actor_id=actor_id,
    )
    if updated is None:
        raise AlertError("Alert not found", 404)
    return updated
