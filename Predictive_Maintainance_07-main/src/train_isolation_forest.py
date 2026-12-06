"""Train Isolation Forest as a secondary unsupervised anomaly signal."""

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_config import MODELS_DIR


def train_isolation_forest() -> None:
    """Fit Isolation Forest on normal records only as a secondary anomaly detector."""
    X_train = joblib.load(MODELS_DIR / "X_train.pkl")
    X_test = joblib.load(MODELS_DIR / "X_test.pkl")
    y_train = joblib.load(MODELS_DIR / "y_train.pkl")
    y_test = joblib.load(MODELS_DIR / "y_test.pkl")

    normal_data = X_train[y_train.to_numpy() == 0]

    model = IsolationForest(
        n_estimators=200,
        contamination=0.034,
        random_state=42,
    )

    print("Training Isolation Forest (secondary anomaly signal)...")
    model.fit(normal_data)

    raw_predictions = model.predict(X_test)
    anomaly_flags = (raw_predictions == -1).astype(int)
    decision_scores = model.decision_function(X_test)

    y_test_arr = y_test.to_numpy()
    normal_anomaly_rate = float(anomaly_flags[y_test_arr == 0].mean())
    failure_anomaly_rate = float(anomaly_flags[y_test_arr == 1].mean())

    print("\n--- ISOLATION FOREST (SECONDARY ANOMALY SIGNAL) ---")
    print(f"Anomaly rate on normal test records:  {normal_anomaly_rate:.3f}")
    print(f"Anomaly rate on failure test records: {failure_anomaly_rate:.3f}")
    print(
        f"Mean decision score -> normal: {float(np.mean(decision_scores[y_test_arr == 0])):.4f}, "
        f"failure: {float(np.mean(decision_scores[y_test_arr == 1])):.4f}"
    )
    print("\nAlignment with failure labels (reference only; not primary classifier):")
    print(confusion_matrix(y_test_arr, anomaly_flags))
    print(classification_report(y_test_arr, anomaly_flags, zero_division=0))

    joblib.dump(model, MODELS_DIR / "isolation_forest_model.pkl")
    print("Isolation Forest model saved successfully!")


if __name__ == "__main__":
    train_isolation_forest()
