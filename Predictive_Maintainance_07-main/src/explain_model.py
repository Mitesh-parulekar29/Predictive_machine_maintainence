
import joblib
import shap
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# Load trained model and test data
model = joblib.load(MODELS_DIR / "xgboost_model.pkl")
X_test = joblib.load(MODELS_DIR / "X_test.pkl")

# Load preprocessor to get feature names
preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
feature_names = preprocessor.get_feature_names_out()

# Convert test data into a DataFrame for SHAP
X_test_df = X_test.toarray() if hasattr(X_test, "toarray") else X_test

import pandas as pd

X_test_df = pd.DataFrame(
    X_test_df,
    columns=feature_names
)

# Use a sample to make explanation faster
sample = X_test_df.sample(
    n=min(500, len(X_test_df)),
    random_state=42
)

# Explain model predictions
explainer = shap.TreeExplainer(model)
shap_values = explainer(sample)

# Create models directory if needed
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Global feature importance
plt.figure()
shap.summary_plot(shap_values, sample, show=False)
plt.tight_layout()
plt.savefig(MODELS_DIR / "shap_summary.png", bbox_inches="tight")
plt.close()

# Feature importance bar chart
plt.figure()
shap.summary_plot(
    shap_values,
    sample,
    plot_type="bar",
    show=False
)
plt.tight_layout()
plt.savefig(MODELS_DIR / "shap_importance.png", bbox_inches="tight")
plt.close()

print("SHAP explanation completed!")
print("Saved: models/shap_summary.png")
print("Saved: models/shap_importance.png")

