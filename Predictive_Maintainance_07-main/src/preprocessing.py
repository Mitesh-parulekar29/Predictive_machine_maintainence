
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
import joblib

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_csv(PROJECT_ROOT / "dataset" / "ai4i2020.csv")

# Select input features and target
X = df[
    [
        "Type",
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear"
    ]
]

y = df["Machine failure"]

# Separate categorical and numerical features
categorical_features = ["Type"]

numerical_features = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear"
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Fit preprocessing only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Create models folder
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Save processed datasets and preprocessor
joblib.dump(preprocessor, MODELS_DIR / "preprocessor.pkl")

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
