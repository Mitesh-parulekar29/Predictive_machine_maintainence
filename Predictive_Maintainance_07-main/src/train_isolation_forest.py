
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# Load preprocessed data
X_train = joblib.load(MODELS_DIR / "X_train.pkl")
X_test = joblib.load(MODELS_DIR / "X_test.pkl")

y_train = joblib.load(MODELS_DIR / "y_train.pkl")
y_test = joblib.load(MODELS_DIR / "y_test.pkl")

# Train only on normal training records
normal_data = X_train[y_train.to_numpy() == 0]

# Create Isolation Forest
model = IsolationForest(
    n_estimators=200,
    contamination=0.034,
    random_state=42
)

print("Training Isolation Forest...")

model.fit(normal_data)

# Predict anomalies
# Isolation Forest: 1 = normal, -1 = anomaly
raw_predictions = model.predict(X_test)

# Convert to project labels:
# 0 = normal, 1 = anomaly
predictions = (raw_predictions == -1).astype(int)

# Evaluation against failure labels
print("\n--- ISOLATION FOREST RESULTS ---")

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# Save model
joblib.dump(
    model,
    MODELS_DIR / "isolation_forest_model.pkl"
)

print("\nIsolation Forest model saved successfully!")
