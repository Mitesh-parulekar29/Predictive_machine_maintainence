
import joblib
from pathlib import Path

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# Load preprocessed data
X_train = joblib.load(MODELS_DIR / "X_train.pkl")
X_test = joblib.load(MODELS_DIR / "X_test.pkl")

y_train = joblib.load(MODELS_DIR / "y_train.pkl")
y_test = joblib.load(MODELS_DIR / "y_test.pkl")

# Handle class imbalance
negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

scale_weight = negative_count / positive_count

# Create XGBoost model
model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_weight,
    eval_metric="logloss",
    random_state=42
)

# Train model
print("Training XGBoost model...")

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

# Evaluation
print("\n--- MODEL RESULTS ---")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("ROC-AUC Score:", roc_auc_score(y_test, y_probability))

# Save model
joblib.dump(model, MODELS_DIR / "xgboost_model.pkl")

print("\nXGBoost model saved successfully!")
