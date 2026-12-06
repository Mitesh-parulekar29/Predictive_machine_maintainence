"""Loads and caches the MaintenanceModel and training feature ranges at startup."""
import json
from pathlib import Path
from typing import Any, Dict, Optional

from app.ml.prediction import MODELS_DIR, MaintenanceModel

_model: Optional[MaintenanceModel] = None
_feature_ranges: Dict[str, Dict[str, float]] = {}
_loaded_dir: Optional[Path] = None
_model_error: Optional[str] = None


def _load_ranges(target_dir: Path) -> Dict[str, Dict[str, float]]:
    ranges_path = target_dir / "feature_ranges.json"
    if not ranges_path.exists():
        return {}
    with open(ranges_path, encoding="utf-8") as f:
        return json.load(f)


def load_model(app=None, models_dir: Optional[Path] = None) -> Optional[MaintenanceModel]:
    """Load the ML model and feature_ranges.json once at startup."""
    global _model, _feature_ranges, _loaded_dir, _model_error

    target_dir = (Path(models_dir) if models_dir is not None else MODELS_DIR).resolve()
    if _model is None or _loaded_dir != target_dir:
        try:
            _model = MaintenanceModel(models_dir=target_dir)
            _feature_ranges = _load_ranges(target_dir)
            _loaded_dir = target_dir
            _model_error = None
        except Exception as exc:
            _model = None
            _feature_ranges = {}
            _loaded_dir = None
            _model_error = f"{type(exc).__name__}: {exc}"
            if app is not None:
                app.logger.exception("Failed to load MaintenanceModel from %s", target_dir)
            return None

    if app is not None and _model is not None:
        app.extensions["maintenance_model"] = _model
        app.extensions["feature_ranges"] = _feature_ranges
    return _model


def get_model() -> MaintenanceModel:
    """Return the cached MaintenanceModel instance, loading it if needed."""
    if _model is None:
        loaded = load_model()
        if loaded is None:
            raise RuntimeError(_model_error or "MaintenanceModel is not loaded")
        return loaded
    return _model


def get_feature_ranges() -> Dict[str, Dict[str, float]]:
    """Return cached numeric feature training-split min/max bounds."""
    if _model is None:
        get_model()
    return _feature_ranges


def is_model_loaded() -> bool:
    """Return True if the MaintenanceModel singleton is currently loaded."""
    return _model is not None


def get_model_status() -> Dict[str, Any]:
    """Return model load status and non-sensitive metadata for health checks."""
    if _model is None:
        return {
            "loaded": False,
            "error": _model_error or "Model not loaded",
        }
    return {
        "loaded": True,
        "dataset": _model.config.get("dataset"),
        "target": _model.config.get("target"),
        "feature_count": len(_model.feature_names),
        "feature_ranges_loaded": bool(_feature_ranges),
        "thresholds": {
            "high": _model.t_high,
            "medium": _model.t_medium,
        },
        "error": None,
    }
