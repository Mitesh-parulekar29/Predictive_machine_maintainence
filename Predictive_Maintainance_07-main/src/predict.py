
import joblib
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# Load trained models
xgb_model = joblib.load(MODELS_DIR / "xgboost_model.pkl")
isolation_model = joblib.load(
    MODELS_DIR / "isolation_forest_model.pkl"
)
preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")

# Sample machine readings
machine_data = pd.DataFrame([{
    "Type": "M",
    "Air temperature": 300.5,
    "Process temperature": 310.5,
    "Rotational speed": 1500,
    "Torque": 45.0,
    "Tool wear": 120
}])

# Transform input using saved preprocessor
processed_data = preprocessor.transform(machine_data)

# XGBoost prediction
failure_probability = xgb_model.predict_proba(
    processed_data
)[0][1]

# Isolation Forest prediction
anomaly_result = isolation_model.predict(processed_data)[0]

is_anomaly = anomaly_result == -1

# Risk level based on failure probability
if failure_probability >= 0.70:
    risk = "HIGH"
elif failure_probability >= 0.30:
    risk = "MEDIUM"
else:
    risk = "LOW"

# Maintenance recommendation
if risk == "HIGH":
    recommendation = "Inspect machine immediately"
elif risk == "MEDIUM" or is_anomaly:
    recommendation = "Schedule machine inspection"
else:
    recommendation = "Continue normal monitoring"

# Display results
print("\n MACHINE HEALTH REPORT ")

print("Machine Type:", machine_data.iloc[0]["Type"])

print(
    "Failure Probability:",
    round(failure_probability * 100, 2), "%"
)

print("Anomaly Detected:", is_anomaly)

print("Maintenance Risk:", risk)

print("Recommendation:", recommendation)


