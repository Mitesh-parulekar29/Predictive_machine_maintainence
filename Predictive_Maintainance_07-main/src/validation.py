"""Strict input validation for predictive maintenance sensor payloads."""

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.features import RAW_FEATURES

ALLOWED_MACHINE_TYPES = ("L", "M", "H")
REQUIRED_FIELDS = tuple(RAW_FEATURES)


@dataclass(frozen=True)
class NumericBounds:
    """Inclusive/exclusive finite numeric limits for a sensor field."""

    min_value: float
    max_value: float
    exclusive_min: bool = False
    unit: str = ""


NUMERIC_FIELD_BOUNDS: dict[str, NumericBounds] = {
    "Air temperature": NumericBounds(250.0, 350.0, exclusive_min=False, unit="K"),
    "Process temperature": NumericBounds(250.0, 450.0, exclusive_min=False, unit="K"),
    "Rotational speed": NumericBounds(0.0, 10000.0, exclusive_min=True, unit="rpm"),
    "Torque": NumericBounds(0.0, 500.0, exclusive_min=True, unit="Nm"),
    "Tool wear": NumericBounds(0.0, 1000.0, exclusive_min=False, unit="min"),
}


class InputValidationError(ValueError):
    """Raised when a prediction payload fails schema or range validation."""

    def __init__(self, message: str, missing_fields: list[str] | None = None):
        super().__init__(message)
        self.missing_fields = missing_fields


def _validate_machine_type(value: Any) -> str:
    """Ensure Type is one of the exact supported product quality variants."""
    if not isinstance(value, str) or value not in ALLOWED_MACHINE_TYPES:
        allowed = ", ".join(ALLOWED_MACHINE_TYPES)
        raise InputValidationError(
            f"Invalid 'Type': expected one of [{allowed}], got {value!r}"
        )
    return value


def _validate_numeric_field(field: str, value: Any) -> float:
    """Ensure a sensor reading is a finite number within realistic physical limits."""
    if isinstance(value, bool) or value is None:
        raise InputValidationError(
            f"Invalid '{field}': must be a finite numeric value, got {value!r}"
        )

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise InputValidationError(f"Invalid '{field}': empty string is not numeric")
        try:
            numeric_value = float(stripped)
        except ValueError as exc:
            raise InputValidationError(
                f"Invalid '{field}': {value!r} is not a valid number"
            ) from exc
    elif isinstance(value, (int, float)):
        numeric_value = float(value)
    else:
        raise InputValidationError(
            f"Invalid '{field}': must be numeric, got {type(value).__name__}"
        )

    if not math.isfinite(numeric_value):
        raise InputValidationError(
            f"Invalid '{field}': value must be finite, got {value!r}"
        )

    bounds = NUMERIC_FIELD_BOUNDS[field]
    below_min = (
        numeric_value <= bounds.min_value
        if bounds.exclusive_min
        else numeric_value < bounds.min_value
    )
    if below_min or numeric_value > bounds.max_value:
        comparator = ">" if bounds.exclusive_min else ">="
        unit_suffix = f" {bounds.unit}" if bounds.unit else ""
        raise InputValidationError(
            f"Invalid '{field}': {numeric_value} is outside realistic range "
            f"({comparator} {bounds.min_value}{unit_suffix} and <= {bounds.max_value}{unit_suffix})"
        )

    return numeric_value


def validate_machine_payload(data: Any) -> dict[str, Any]:
    """Validate and normalize a single machine sensor JSON payload."""
    if not isinstance(data, dict):
        raise InputValidationError("JSON object required")

    missing = [field for field in REQUIRED_FIELDS if field not in data]
    if missing:
        raise InputValidationError("Missing required fields", missing_fields=missing)

    validated: dict[str, Any] = {"Type": _validate_machine_type(data["Type"])}
    for field in REQUIRED_FIELDS[1:]:
        validated[field] = _validate_numeric_field(field, data[field])

    return validated


def validate_machine_dataframe(data: Any) -> pd.DataFrame:
    """Validate a payload and return a single-row DataFrame ordered for preprocessing."""
    validated = validate_machine_payload(data)
    return pd.DataFrame([[validated[col] for col in RAW_FEATURES]], columns=RAW_FEATURES)
