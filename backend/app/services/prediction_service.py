"""Prediction service orchestrating validation, inference, range flagging, persistence, and history."""
import csv
import io
from datetime import datetime, time, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.ml.model_loader import get_feature_ranges, get_model
from app.models import prediction as prediction_repo
from app.services.alert_service import create_alert_for_prediction
from app.services.recommendation_service import (
    SCREENING_DISCLAIMER,
    get_screening_guidance,
    map_risk_to_status,
)
from app.utils.validators import InvalidInput, validate_input

ALLOWED_RISKS = {"HIGH", "MEDIUM", "LOW"}
ALLOWED_STATUSES = {"healthy": "Healthy", "at risk": "At Risk", "critical": "Critical"}
ALLOWED_SORT_FIELDS = {"created_at", "failure_probability", "machine_id", "maintenance_risk"}


class HistoryQueryError(Exception):
    """Raised when history filter/sort query parameters are invalid."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _extract_machine_id(data: Dict[str, Any]) -> str:
    if not isinstance(data, dict):
        raise InvalidInput(["JSON object required"])
    raw = data.get("machine_id")
    if raw is None:
        return "UNASSIGNED"
    if not isinstance(raw, str) or not raw.strip():
        raise InvalidInput(["machine_id must be a non-empty string"])
    return raw.strip()


def compute_range_observations(
    clean_input: Dict[str, Any],
    feature_ranges: Dict[str, Dict[str, float]],
) -> List[Dict[str, Any]]:
    """Flag valid numeric inputs that fall outside the training split min/max."""
    observations: List[Dict[str, Any]] = []
    for feature, bounds in feature_ranges.items():
        value = clean_input.get(feature)
        if value is None:
            continue
        t_min = bounds["min"]
        t_max = bounds["max"]
        if value < t_min or value > t_max:
            direction = "below" if value < t_min else "above"
            observations.append({
                "feature": feature,
                "value": value,
                "training_min": t_min,
                "training_max": t_max,
                "direction": direction,
                "message": (
                    f"{feature} ({value}) is {direction} the training data range "
                    f"({t_min} to {t_max})"
                ),
            })
    return observations


def run_prediction(data: Dict[str, Any], user_id: Optional[str] = None) -> Dict[str, Any]:
    """Validate input, run XGBoost screening inference, persist prediction and alert."""
    machine_id = _extract_machine_id(data)
    clean_input = validate_input(data)

    model = get_model()
    raw_result = model.predict(clean_input)

    risk = raw_result["maintenance_risk"]
    status = map_risk_to_status(risk)
    recommendation = get_screening_guidance(risk, raw_result["recommendation"])
    range_observations = compute_range_observations(clean_input, get_feature_ranges())

    saved_prediction = prediction_repo.create_prediction(
        machine_id=machine_id,
        input_data=clean_input,
        failure_probability=raw_result["failure_probability"],
        maintenance_risk=risk,
        status=status,
        top_factors=raw_result["top_factors"],
        range_observations=range_observations,
        recommendation=recommendation,
        created_by=user_id,
    )

    alert_doc = create_alert_for_prediction(
        machine_id=machine_id,
        prediction_id=saved_prediction["id"],
        maintenance_risk=risk,
        failure_probability=raw_result["failure_probability"],
        recommendation=recommendation,
    )

    return {
        "prediction_id": saved_prediction["id"],
        "machine_id": machine_id,
        "failure_probability": raw_result["failure_probability"],
        "maintenance_risk": risk,
        "status": status,
        "recommendation": recommendation,
        "top_factors": raw_result["top_factors"],
        "range_observations": range_observations,
        "screening_tool": True,
        "disclaimer": SCREENING_DISCLAIMER,
        "alert_id": alert_doc["id"] if alert_doc else None,
        "created_at": saved_prediction["created_at"],
    }


def _parse_iso_date(raw: str, end_of_day: bool = False) -> datetime:
    cleaned = raw.strip()
    date_only = len(cleaned) == 10 and "T" not in cleaned
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise HistoryQueryError(f"Invalid ISO date format: {raw}", 400) from exc

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)

    if date_only and end_of_day:
        dt = datetime.combine(dt.date(), time(23, 59, 59, 999999), tzinfo=timezone.utc)
    return dt


def _csv_safe(value: Any) -> Any:
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def query_history(
    *,
    machine_id: Optional[str] = None,
    risk: Optional[str] = None,
    result: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    sort_by: str = "created_at",
    sort_order: str = "desc",
    page: int = 1,
    limit: int = 20,
    unpaginated: bool = False,
) -> Tuple[List[Dict[str, Any]], int]:
    """Build filtered prediction history query and return matching records + total count."""
    filters: Dict[str, Any] = {}

    if machine_id and machine_id.strip():
        filters["machine_id"] = machine_id.strip()

    if risk and risk.strip():
        normalized_risk = risk.strip().upper()
        if normalized_risk not in ALLOWED_RISKS:
            raise HistoryQueryError("risk must be HIGH, MEDIUM, or LOW", 400)
        filters["maintenance_risk"] = normalized_risk

    if result and result.strip():
        normalized_status = ALLOWED_STATUSES.get(result.strip().lower())
        if normalized_status is None:
            raise HistoryQueryError("result must be Healthy, At Risk, or Critical", 400)
        filters["status"] = normalized_status

    created_range: Dict[str, datetime] = {}
    if start_date and start_date.strip():
        created_range["$gte"] = _parse_iso_date(start_date, end_of_day=False)
    if end_date and end_date.strip():
        created_range["$lte"] = _parse_iso_date(end_date, end_of_day=True)
    if created_range:
        filters["created_at"] = created_range

    if sort_by not in ALLOWED_SORT_FIELDS:
        raise HistoryQueryError(
            f"sort_by must be one of: {', '.join(sorted(ALLOWED_SORT_FIELDS))}",
            400,
        )

    order_norm = (sort_order or "desc").strip().lower()
    if order_norm not in ("asc", "desc"):
        raise HistoryQueryError("sort_order must be 'asc' or 'desc'", 400)
    sort_dir = 1 if order_norm == "asc" else -1

    if unpaginated:
        return prediction_repo.list_predictions(
            filters=filters,
            sort_by=sort_by,
            sort_dir=sort_dir,
            skip=0,
            limit=0,
        )

    page = max(1, page)
    limit = min(max(1, limit), 100)
    skip = (page - 1) * limit
    return prediction_repo.list_predictions(
        filters=filters,
        sort_by=sort_by,
        sort_dir=sort_dir,
        skip=skip,
        limit=limit,
    )


def get_history_item(prediction_id: str) -> Optional[Dict[str, Any]]:
    """Fetch a single prediction detail record by ID."""
    return prediction_repo.find_by_id(prediction_id)


def render_history_csv(items: List[Dict[str, Any]]) -> str:
    """Serialize prediction history rows to CSV format."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "id",
        "machine_id",
        "machine_type",
        "failure_probability_pct",
        "maintenance_risk",
        "status",
        "temperature_c",
        "vibration_mms",
        "operational_hours",
        "recommendation",
        "created_at",
    ])
    for item in items:
        inp = item.get("input") or {}
        writer.writerow([
            _csv_safe(item.get("id")),
            _csv_safe(item.get("machine_id")),
            _csv_safe(inp.get("Machine_Type")),
            item.get("failure_probability"),
            _csv_safe(item.get("maintenance_risk")),
            _csv_safe(item.get("status")),
            inp.get("Temperature_C"),
            inp.get("Vibration_mms"),
            inp.get("Operational_Hours"),
            _csv_safe(item.get("recommendation")),
            _csv_safe(item.get("created_at")),
        ])
    return buf.getvalue()
