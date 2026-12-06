"""Dataset splitting and preprocessing pipeline."""

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import RAW_FEATURES, build_preprocessor
from src.model_config import DATASET_DIR, MODELS_DIR


def run_preprocessing() -> None:
    """Split dataset into train/test once and persist leak-free preprocessed artifacts."""
    df = pd.read_csv(DATASET_DIR / "ai4i2020.csv")

    X = df[RAW_FEATURES]
    y = df["Machine failure"]

    # Hold out 20% stratified test set for single final evaluation only.
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train_raw)
    X_test_processed = preprocessor.transform(X_test_raw)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.pkl")
    joblib.dump(X_train_raw, MODELS_DIR / "X_train_raw.pkl")
    joblib.dump(X_train_processed, MODELS_DIR / "X_train.pkl")
    joblib.dump(X_test_processed, MODELS_DIR / "X_test.pkl")
    joblib.dump(y_train, MODELS_DIR / "y_train.pkl")
    joblib.dump(y_test, MODELS_DIR / "y_test.pkl")

    print("Preprocessing completed successfully!")
    print("Training records:", X_train_processed.shape[0])
    print("Testing records:", X_test_processed.shape[0])
    print("Training failures:", int(y_train.sum()))
    print("Testing failures:", int(y_test.sum()))
    print("Processed feature count:", X_train_processed.shape[1])


if __name__ == "__main__":
    run_preprocessing()
