"""Input validation for machine readings (used by predict.py and the API).

Target column:  Failure_Within_7_Days
Excluded:       Machine_ID (identifier), Remaining_Useful_Life_days (leaks the target)
"""
import math

MACHINE_TYPES = [
    "3D_Printer", "AGV", "Automated_Screwdriver", "Boiler", "CMM", "CNC_Lathe",
    "CNC_Mill", "Carton_Former", "Compressor", "Conveyor_Belt", "Crane", "Dryer",
    "Forklift_Electric", "Furnace", "Grinder", "Heat_Exchanger", "Hydraulic_Press",
    "Industrial_Chiller", "Injection_Molder", "Labeler", "Laser_Cutter", "Mixer",
    "Palletizer", "Pick_and_Place", "Press_Brake", "Pump", "Robot_Arm",
    "Shrink_Wrapper", "Shuttle_System", "Vacuum_Packer", "Valve_Controller",
    "Vision_System", "XRay_Inspector",
]

# Always required
REQUIRED_NUMERIC = {
    # name: (min, max) observed in the dataset, rounded outward
    "Installation_Year": (2000.0, 2040.0),
    "Operational_Hours": (0.0, 100000.0),
    "Temperature_C": (-15.8, 127.4),
    "Vibration_mms": (-17.9, 32.5),
    "Sound_dB": (23.6, 120.8),
    "Oil_Level_pct": (0.0, 100.0),
    "Coolant_Level_pct": (0.0, 100.0),
    "Power_Consumption_kW": (-222.8, 544.3),
    "Last_Maintenance_Days_Ago": (0.0, 365.0),
    "Maintenance_History_Count": (0.0, 18.0),
    "Failure_History_Count": (0.0, 12.0),
    "Error_Codes_Last_30_Days": (0.0, 13.0),
    "AI_Override_Events": (0.0, 11.0),
}

# Optional: only some machine types have these sensors. Blank/null is allowed.
OPTIONAL_NUMERIC = {
    "Laser_Intensity": (34.9, 114.4),
    "Hydraulic_Pressure_bar": (52.6, 185.4),
    "Coolant_Flow_L_min": (-0.2, 80.8),
    "Heat_Index": (296.4, 694.2),
}

REQUIRED_FIELDS = ["Machine_Type", "AI_Supervision"] + list(REQUIRED_NUMERIC)
ALL_FEATURES = ["Machine_Type"] + list(REQUIRED_NUMERIC) + ["AI_Supervision"] + list(OPTIONAL_NUMERIC)


class InvalidInput(Exception):
    """Raised when a reading fails validation. .errors is a list of messages."""

    def __init__(self, errors):
        super().__init__("; ".join(errors))
        self.errors = errors


def _to_number(value):
    if isinstance(value, bool):
        raise ValueError
    number = float(value)
    if not math.isfinite(number):
        raise ValueError
    return number


def _to_bool(value):
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return float(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0"):
        return 1.0 if value.strip().lower() in ("true", "1") else 0.0
    raise ValueError


def validate_input(data):
    """Return a cleaned dict of features (optional missing sensors become None), or raise InvalidInput."""
    if not isinstance(data, dict):
        raise InvalidInput(["JSON object required"])

    missing = [f for f in REQUIRED_FIELDS if f not in data or data[f] in (None, "")]
    if missing:
        raise InvalidInput([f"Missing field: {f}" for f in missing])

    errors, clean = [], {}

    machine_type = str(data["Machine_Type"]).strip()
    lookup = {t.lower(): t for t in MACHINE_TYPES}
    if machine_type.lower() in lookup:
        clean["Machine_Type"] = lookup[machine_type.lower()]
    else:
        errors.append("Machine_Type must be one of: " + ", ".join(MACHINE_TYPES))

    try:
        clean["AI_Supervision"] = _to_bool(data["AI_Supervision"])
    except ValueError:
        errors.append("AI_Supervision must be true or false")

    for field, (low, high) in REQUIRED_NUMERIC.items():
        try:
            number = _to_number(data[field])
        except (TypeError, ValueError):
            errors.append(f"{field} must be a number")
            continue
        if not (low <= number <= high):
            errors.append(f"{field} must be between {low} and {high}")
        else:
            clean[field] = number

    for field, (low, high) in OPTIONAL_NUMERIC.items():
        value = data.get(field)
        if value in (None, ""):
            clean[field] = None  # sensor not present on this machine type
            continue
        try:
            number = _to_number(value)
        except (TypeError, ValueError):
            errors.append(f"{field} must be a number or empty")
            continue
        if not (low <= number <= high):
            errors.append(f"{field} must be between {low} and {high}")
        else:
            clean[field] = number

    if errors:
        raise InvalidInput(errors)
    return clean
