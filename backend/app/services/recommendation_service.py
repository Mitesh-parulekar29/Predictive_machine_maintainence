"""Risk-to-status mapping and screening-safe maintenance guidance."""
from typing import Dict

RISK_TO_STATUS: Dict[str, str] = {
    "HIGH": "Critical",
    "MEDIUM": "At Risk",
    "LOW": "Healthy",
}

RISK_RECOMMENDATIONS: Dict[str, str] = {
    "HIGH": "Inspect machine immediately; elevated screening risk detected.",
    "MEDIUM": "Schedule machine inspection; moderate screening risk detected.",
    "LOW": "Continue normal monitoring; low screening risk detected.",
}

SCREENING_DISCLAIMER = (
    "This model is a statistical screening tool only. Failure probability reflects similarity "
    "to historical patterns and does not predict time-to-failure, early-warning lead time, "
    "or identify a specific damaged component."
)


def map_risk_to_status(risk: str) -> str:
    """Map HIGH/MEDIUM/LOW risk band to Critical/At Risk/Healthy status."""
    return RISK_TO_STATUS.get(risk, "Healthy")


def get_screening_guidance(risk: str, model_recommendation: str = "") -> str:
    """Return a screening-safe maintenance recommendation for a risk band."""
    return RISK_RECOMMENDATIONS.get(risk) or model_recommendation
