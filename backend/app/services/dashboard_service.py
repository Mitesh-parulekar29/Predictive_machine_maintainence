"""Dashboard aggregation service built from latest machine predictions."""
from typing import Any, Dict

from app.models import alert as alert_repo
from app.models import machine as machine_repo
from app.models import prediction as prediction_repo


def get_dashboard_data() -> Dict[str, Any]:
    """Compute machine health status counts, flagged high-risk counts, and recent activity."""
    latest_per_machine = prediction_repo.get_latest_per_machine()
    machines = machine_repo.list_machines()
    recent_predictions, total_predictions = prediction_repo.list_predictions(
        sort_by="created_at",
        sort_dir=-1,
        skip=0,
        limit=10,
    )
    _, open_alerts_count = alert_repo.list_alerts(resolved=False, skip=0, limit=1)

    status_counts = {"Healthy": 0, "At Risk": 0, "Critical": 0}
    for pred in latest_per_machine:
        status = pred.get("status")
        if status in status_counts:
            status_counts[status] += 1

    recent_activity = [
        {
            "id": p["id"],
            "machine_id": p["machine_id"],
            "machine_type": (p.get("input") or {}).get("Machine_Type"),
            "failure_probability": p["failure_probability"],
            "maintenance_risk": p["maintenance_risk"],
            "status": p["status"],
            "created_at": p["created_at"],
        }
        for p in recent_predictions
    ]

    return {
        "health_counts": {
            "healthy": status_counts["Healthy"],
            "at_risk": status_counts["At Risk"],
            "critical": status_counts["Critical"],
        },
        "predicted_failures": status_counts["Critical"],
        "total_registered_machines": len(machines),
        "monitored_machines": len(latest_per_machine),
        "total_predictions": total_predictions,
        "open_alerts": open_alerts_count,
        "recent_activity": recent_activity,
    }
