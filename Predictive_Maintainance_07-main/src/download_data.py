from ucimlrepo import fetch_ucirepo
import pandas as pd
from pathlib import Path

# Download AI4I 2020 dataset
dataset = fetch_ucirepo(id=601)

X = dataset.data.features
y = dataset.data.targets

# Combine features and target
df = pd.concat([X, y], axis=1)

# Get project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Create dataset folder if it doesn't exist
DATASET_DIR = PROJECT_ROOT / "dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

# Save CSV file
output_path = DATASET_DIR / "ai4i2020.csv"
df.to_csv(output_path, index=False)

print("Dataset downloaded successfully!")
print("Dataset shape:", df.shape)
print("Saved at:", output_path)
print(df.head())