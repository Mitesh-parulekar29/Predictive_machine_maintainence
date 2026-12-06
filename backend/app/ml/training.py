"""
Training pipeline for factory_sensor_simulator_2040.csv.

Target:  Failure_Within_7_Days
Split:   80% trainval / 20% test (test used ONCE at the end)
         trainval -> 80% train / 20% validation
Steps:   1. 5-fold stratified CV on trainval
         2. Fit preprocessor + XGBoost on train only
         3. Tune risk thresholds on validation only
         4. Evaluate once on test and save everything
"""
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from app.utils.validators import ALL_FEATURES, MACHINE_TYPES, OPTIONAL_NUMERIC, REQUIRED_NUMERIC

SEED = 42
TARGET = "Failure_Within_7_Days"
TARGET_RECALL_HIGH = 0.85    # HIGH risk: catch at least 85% of failures
TARGET_RECALL_MEDIUM = 0.95  # MEDIUM risk: catch at least 95% of failures

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # backend/
DATA_FILE = PROJECT_ROOT / "dataset" / "factory_sensor_simulator_2040.csv"
MODELS_DIR = PROJECT_ROOT / "models"

CATEGORICAL = ["Machine_Type"]
NUMERIC = list(REQUIRED_NUMERIC) + ["AI_Supervision"] + list(OPTIONAL_NUMERIC)


def make_preprocessor():
    # Numeric columns pass through unchanged (XGBoost handles NaN natively).
    # Machine_Type is one-hot encoded.
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC),
            ("cat", OneHotEncoder(categories=[MACHINE_TYPES], handle_unknown="error",
                                  sparse_output=False), CATEGORICAL),
        ],
    )


def make_model(y):
    weight = (y == 0).sum() / (y == 1).sum()
    return XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        scale_pos_weight=weight, eval_metric="logloss", random_state=SEED,
    )


def dense(X):
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=float)


def clean_name(name):
    return name.split("__", 1)[-1].replace(" ", "_")


def pick_threshold(y_true, proba, min_recall):
    """Highest-precision threshold that still reaches min_recall on this data."""
    best = None
    for t in np.arange(0.05, 0.96, 0.01):
        pred = proba >= t
        if recall_score(y_true, pred, zero_division=0) < min_recall:
            continue
        precision = precision_score(y_true, pred, zero_division=0)
        if best is None or precision > best[1] or (precision == best[1] and t > best[0]):
            best = (round(float(t), 2), precision)
    return best[0] if best else 0.05


def metrics_at(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "recall": round(recall_score(y_true, pred, zero_division=0), 3),
        "precision": round(precision_score(y_true, pred, zero_division=0), 3),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def load_data():
    df = pd.read_csv(DATA_FILE)
    df["AI_Supervision"] = df["AI_Supervision"].astype(float)
    unknown = set(df["Machine_Type"]) - set(MACHINE_TYPES)
    if unknown:
        raise ValueError(f"Machine types missing from validation.py: {unknown}")
    X = df[ALL_FEATURES]
    y = df[TARGET].astype(int)
    return X, y


def main():
    X, y = load_data()
    print(f"Rows: {len(X)}  Failures: {int(y.sum())} ({y.mean():.2%})")

    X_trval, X_test, y_trval, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trval, y_trval, test_size=0.2, random_state=SEED, stratify=y_trval)

    # 1. Cross-validation on trainval (preprocessor fit inside each fold: no leakage)
    print("Running 5-fold stratified cross-validation...")
    cv = {"roc_auc": [], "pr_auc": [], "recall_at_0.5": [], "precision_at_0.5": []}
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_trval, y_trval):
        pre = make_preprocessor().fit(X_trval.iloc[tr])
        Xtr, Xva = dense(pre.transform(X_trval.iloc[tr])), dense(pre.transform(X_trval.iloc[va]))
        ytr, yva = y_trval.iloc[tr], y_trval.iloc[va]
        proba = make_model(ytr).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
        pred = proba >= 0.5
        cv["roc_auc"].append(roc_auc_score(yva, proba))
        cv["pr_auc"].append(average_precision_score(yva, proba))
        cv["recall_at_0.5"].append(recall_score(yva, pred, zero_division=0))
        cv["precision_at_0.5"].append(precision_score(yva, pred, zero_division=0))
    cv_summary = {k: {"mean": round(float(np.mean(v)), 3), "std": round(float(np.std(v)), 3)}
                  for k, v in cv.items()}

    # 2. Final fit on train only
    preprocessor = make_preprocessor().fit(X_train)
    model = make_model(y_train).fit(dense(preprocessor.transform(X_train)), y_train)
    val_proba = model.predict_proba(dense(preprocessor.transform(X_val)))[:, 1]

    # 3. Tune thresholds on validation only
    t_high = pick_threshold(y_val, val_proba, TARGET_RECALL_HIGH)
    t_medium = min(pick_threshold(y_val, val_proba, TARGET_RECALL_MEDIUM), t_high)

    # 4. One-time test evaluation
    test_proba = model.predict_proba(dense(preprocessor.transform(X_test)))[:, 1]
    test_results = {
        "roc_auc": round(roc_auc_score(y_test, test_proba), 3),
        "pr_auc": round(average_precision_score(y_test, test_proba), 3),
        "high_band": metrics_at(y_test, test_proba, t_high),
        "medium_band": metrics_at(y_test, test_proba, t_medium),
    }

    # Save
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    feature_names = [clean_name(n) for n in preprocessor.get_feature_names_out()]
    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.pkl")
    joblib.dump(model, MODELS_DIR / "xgboost_model.pkl")
    config = {
        "dataset": DATA_FILE.name,
        "target": TARGET,
        "trained_on": datetime.now().isoformat(timespec="seconds"),
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
        "feature_names": feature_names,
        "thresholds": {"high": t_high, "medium": t_medium},
        "threshold_targets": {"high_recall": TARGET_RECALL_HIGH, "medium_recall": TARGET_RECALL_MEDIUM},
        "cross_validation": cv_summary,
        "validation_at_thresholds": {
            "high_band": metrics_at(y_val, val_proba, t_high),
            "medium_band": metrics_at(y_val, val_proba, t_medium),
        },
        "test": test_results,
    }
    with open(MODELS_DIR / "model_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\n--- CROSS-VALIDATION (trainval, 5 folds) ---")
    for k, v in cv_summary.items():
        print(f"{k:20s} {v['mean']:.3f} +/- {v['std']:.3f}")
    print(f"\nThresholds from validation: HIGH >= {t_high}, MEDIUM >= {t_medium}")
    print("\n--- TEST SET (used once) ---")
    print("ROC-AUC:", test_results["roc_auc"], " PR-AUC:", test_results["pr_auc"])
    for band in ("high_band", "medium_band"):
        m = test_results[band]
        print(f"{band}: threshold={m['threshold']} recall={m['recall']} "
              f"precision={m['precision']} {m['confusion_matrix']}")
    print("\nSaved: preprocessor.pkl, xgboost_model.pkl, model_config.json")


if __name__ == "__main__":
    main()
