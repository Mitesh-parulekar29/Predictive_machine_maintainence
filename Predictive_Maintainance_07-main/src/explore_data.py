import pandas as pd
from pathlib import Path

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load dataset
file_path = PROJECT_ROOT / "dataset" / "ai4i2020.csv"
df = pd.read_csv(file_path)

# Basic information
print("\n DATASET SHAPE ")
print(df.shape)

print("\n COLUMN NAMES ")
print(df.columns.tolist())

print("\n DATA TYPES")
print(df.dtypes)

print("\n MISSING VALUES")
print(df.isnull().sum())

print("\nFAILURE DISTRIBUTION")
print(df["Machine failure"].value_counts())

print("\n STATISTICAL SUMMARY ")
print(df.describe())