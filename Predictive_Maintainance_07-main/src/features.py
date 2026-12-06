"""Shared feature definitions and domain feature engineering."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_FEATURES = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]

CATEGORICAL_FEATURES = ["Type"]

BASE_NUMERICAL_FEATURES = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]

ENGINEERED_FEATURES = [
    "Temp_diff",
    "Power",
    "Wear_torque",
]

ALL_NUMERICAL_FEATURES = BASE_NUMERICAL_FEATURES + ENGINEERED_FEATURES
ALLOWED_TYPES = ["L", "M", "H"]


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute physical interaction features from raw sensor readings."""
    enriched = df.copy()
    enriched["Temp_diff"] = enriched["Process temperature"] - enriched["Air temperature"]
    enriched["Power"] = enriched["Torque"] * enriched["Rotational speed"] * (2.0 * np.pi / 60.0)
    enriched["Wear_torque"] = enriched["Tool wear"] * enriched["Torque"]
    return enriched


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer that appends domain-engineered features."""

    def fit(self, X: pd.DataFrame, y=None):
        """Stateless fit returning self with recorded output feature names."""
        self.feature_names_out_ = list(RAW_FEATURES) + list(ENGINEERED_FEATURES)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame containing raw and engineered features."""
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=RAW_FEATURES)
        return add_domain_features(df[RAW_FEATURES])

    def get_feature_names_out(self, input_features=None):
        """Return output feature names for Pipeline compatibility."""
        return np.asarray(list(RAW_FEATURES) + list(ENGINEERED_FEATURES), dtype=object)


def build_preprocessor() -> Pipeline:
    """Create the end-to-end preprocessing pipeline for training and inference."""
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ALL_NUMERICAL_FEATURES),
            (
                "cat",
                OneHotEncoder(categories=[ALLOWED_TYPES], handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("features", DomainFeatureEngineer()),
            ("columns", column_transformer),
        ]
    )
