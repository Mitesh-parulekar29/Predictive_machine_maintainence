"""Loads the trained artifacts and produces a maintenance report for one reading."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from app.utils.validators import ALL_FEATURES, validate_input

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # backend/
MODELS_DIR = PROJECT_ROOT / "models"


def _dense(X):
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=float)


class MaintenanceModel:
    def __init__(self, models_dir=MODELS_DIR):
        self.preprocessor = joblib.load(models_dir / "preprocessor.pkl")
        self.model = joblib.load(models_dir / "xgboost_model.pkl")
        with open(models_dir / "model_config.json") as f:
            self.config = json.load(f)
        self.feature_names = self.config["feature_names"]
        self.t_high = self.config["thresholds"]["high"]
        self.t_medium = self.config["thresholds"]["medium"]

    def predict(self, data):
        """Validate a reading and return the health report. Raises InvalidInput."""
        clean = validate_input(data)
        frame = pd.DataFrame([clean], columns=ALL_FEATURES)
        X = _dense(self.preprocessor.transform(frame))

        probability = float(self.model.predict_proba(X)[0, 1])

        if probability >= self.t_high:
            risk = "HIGH"
            recommendation = "Inspect machine immediately"
        elif probability >= self.t_medium:
            risk = "MEDIUM"
            recommendation = "Schedule machine inspection"
        else:
            risk = "LOW"
            recommendation = "Continue normal monitoring"

        return {
            "failure_probability": round(probability * 100, 2),
            "maintenance_risk": risk,
            "recommendation": recommendation,
            "top_factors": self._top_factors(X, k=3),
        }

    def _top_factors(self, X, k=3):
        """Features pushing this prediction toward failure (XGBoost native contributions)."""
        dmatrix = xgb.DMatrix(X, feature_names=self.feature_names)
        contribs = self.model.get_booster().predict(dmatrix, pred_contribs=True)[0]
        ranked = sorted(zip(self.feature_names, contribs[:-1]), key=lambda t: -t[1])
        return [
            {"feature": name, "impact": round(float(value), 3)}
            for name, value in ranked[:k]
            if value > 0
        ]
