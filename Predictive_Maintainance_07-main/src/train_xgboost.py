"""Train XGBoost classifier with repeated CV, cost-based threshold tuning, and single test evaluation."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_preprocessor
from src.model_config import MODELS_DIR, save_model_config

FN_COST = 10.0
FP_COST = 1.0
HIGH_RISK_FN_COST = 3.0


def _build_xgb_classifier() -> XGBClassifier:
    """Create the calibrated XGBoost classifier configuration."""
    return XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
    )


def find_cost_optimal_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    fn_cost: float,
    fp_cost: float,
) -> tuple[float, float]:
    """Find the probability threshold minimizing total misclassification cost."""
    thresholds = np.linspace(0.03, 0.95, 185)
    best_threshold = 0.5
    best_cost = float("inf")

    for threshold in thresholds:
        preds = (y_probs >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        total_cost = float(fn) * fn_cost + float(fp) * fp_cost
        if total_cost < best_cost:
            best_cost = total_cost
            best_threshold = float(threshold)

    return round(best_threshold, 4), best_cost


def _compute_metrics(y_true: np.ndarray, y_probs: np.ndarray, threshold: float) -> dict[str, float]:
    """Compute binary classification metrics at a specific probability threshold."""
    preds = (y_probs >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_probs)),
        "pr_auc": float(average_precision_score(y_true, y_probs)),
    }


def run_repeated_cv(
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    n_repeats: int = 3,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Run RepeatedStratifiedKFold CV fitting preprocessing inside every fold."""
    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=42,
    )
    oof_probs_sum = np.zeros(len(X_train_raw), dtype=float)
    oof_counts = np.zeros(len(X_train_raw), dtype=float)
    fold_records: list[tuple[np.ndarray, np.ndarray]] = []

    y_arr = y_train.to_numpy()
    for tr_idx, val_idx in rskf.split(X_train_raw, y_arr):
        fold_pre = build_preprocessor()
        X_tr_p = fold_pre.fit_transform(X_train_raw.iloc[tr_idx])
        X_val_p = fold_pre.transform(X_train_raw.iloc[val_idx])

        clf = _build_xgb_classifier()
        clf.fit(X_tr_p, y_arr[tr_idx])

        val_probs = clf.predict_proba(X_val_p)[:, 1]
        oof_probs_sum[val_idx] += val_probs
        oof_counts[val_idx] += 1.0
        fold_records.append((y_arr[val_idx], val_probs))

    oof_probs = oof_probs_sum / oof_counts
    return oof_probs, fold_records


def run_temporal_validation(
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    threshold: float,
) -> dict[str, float]:
    """Evaluate chronological 80/20 split within the training set (no test leakage)."""
    ordered_idx = X_train_raw.index.sort_values()
    X_ordered = X_train_raw.loc[ordered_idx]
    y_ordered = y_train.loc[ordered_idx].to_numpy()

    split_point = int(len(X_ordered) * 0.8)
    pre = build_preprocessor()
    X_early = pre.fit_transform(X_ordered.iloc[:split_point])
    X_late = pre.transform(X_ordered.iloc[split_point:])

    clf = _build_xgb_classifier()
    clf.fit(X_early, y_ordered[:split_point])
    late_probs = clf.predict_proba(X_late)[:, 1]
    return _compute_metrics(y_ordered[split_point:], late_probs, threshold)


def train_and_evaluate() -> None:
    """Execute CV validation, cost-based threshold tuning, final training, and single test evaluation."""
    X_train_raw = joblib.load(MODELS_DIR / "X_train_raw.pkl")
    X_train = joblib.load(MODELS_DIR / "X_train.pkl")
    X_test = joblib.load(MODELS_DIR / "X_test.pkl")
    y_train = joblib.load(MODELS_DIR / "y_train.pkl")
    y_test = joblib.load(MODELS_DIR / "y_test.pkl")

    print("Running RepeatedStratifiedKFold (5x3) cross-validation on training set...")
    oof_probs, fold_records = run_repeated_cv(X_train_raw, y_train)
    y_train_arr = y_train.to_numpy()

    failure_threshold, oof_cost = find_cost_optimal_threshold(
        y_train_arr, oof_probs, fn_cost=FN_COST, fp_cost=FP_COST
    )
    high_risk_threshold, _ = find_cost_optimal_threshold(
        y_train_arr, oof_probs, fn_cost=HIGH_RISK_FN_COST, fp_cost=FP_COST
    )
    high_risk_threshold = max(high_risk_threshold, failure_threshold)

    default_fold_metrics = [_compute_metrics(y_v, p_v, 0.5) for y_v, p_v in fold_records]
    tuned_fold_metrics = [_compute_metrics(y_v, p_v, failure_threshold) for y_v, p_v in fold_records]

    def summarize(records: list[dict[str, float]], key: str) -> tuple[float, float]:
        vals = [r[key] for r in records]
        return float(np.mean(vals)), float(np.std(vals))

    print("\n--- CROSS-VALIDATION SUMMARY (15 validation folds) ---")
    for label, records in [
        ("Default threshold (0.50)", default_fold_metrics),
        (f"Cost-tuned threshold ({failure_threshold:.4f})", tuned_fold_metrics),
    ]:
        p_m, p_s = summarize(records, "precision")
        r_m, r_s = summarize(records, "recall")
        f1_m, f1_s = summarize(records, "f1")
        auc_m, auc_s = summarize(records, "roc_auc")
        pr_m, pr_s = summarize(records, "pr_auc")
        print(
            f"{label}: Precision={p_m:.3f}+/-{p_s:.3f}, Recall={r_m:.3f}+/-{r_s:.3f}, "
            f"F1={f1_m:.3f}+/-{f1_s:.3f}, ROC-AUC={auc_m:.4f}+/-{auc_s:.4f}, PR-AUC={pr_m:.4f}+/-{pr_s:.4f}"
        )

    print(
        f"OOF Calibration Brier Score: {brier_score_loss(y_train_arr, oof_probs):.4f}"
    )
    print(
        f"Tuned thresholds -> failure_threshold={failure_threshold:.4f} (FN:FP={FN_COST:.0f}:{FP_COST:.0f}), "
        f"high_risk_threshold={high_risk_threshold:.4f} (FN:FP={HIGH_RISK_FN_COST:.0f}:{FP_COST:.0f})"
    )

    temporal_metrics = run_temporal_validation(X_train_raw, y_train, failure_threshold)
    print(
        "Temporal validation split (within training set @ tuned threshold): "
        f"Precision={temporal_metrics['precision']:.3f}, Recall={temporal_metrics['recall']:.3f}, "
        f"F1={temporal_metrics['f1']:.3f}, ROC-AUC={temporal_metrics['roc_auc']:.4f}"
    )

    # Train final model on full preprocessed training set
    print("\nTraining final XGBoost model on full training set...")
    final_model = _build_xgb_classifier()
    final_model.fit(X_train, y_train_arr)

    # Single final evaluation on held-out test set
    y_test_arr = y_test.to_numpy()
    y_test_probs = final_model.predict_proba(X_test)[:, 1]
    y_test_pred_tuned = (y_test_probs >= failure_threshold).astype(int)
    y_test_pred_default = (y_test_probs >= 0.5).astype(int)

    test_metrics_tuned = _compute_metrics(y_test_arr, y_test_probs, failure_threshold)
    test_metrics_default = _compute_metrics(y_test_arr, y_test_probs, 0.5)

    print("\n--- FINAL TEST SET EVALUATION (SINGLE HOLDOUT RUN) ---")
    print(
        f"Default 0.50 -> Accuracy={test_metrics_default['accuracy']:.4f}, "
        f"Precision={test_metrics_default['precision']:.3f}, Recall={test_metrics_default['recall']:.3f}"
    )
    print(
        f"Tuned {failure_threshold:.4f} -> Accuracy={test_metrics_tuned['accuracy']:.4f}, "
        f"Precision={test_metrics_tuned['precision']:.3f}, Recall={test_metrics_tuned['recall']:.3f}, "
        f"F1={test_metrics_tuned['f1']:.3f}, ROC-AUC={test_metrics_tuned['roc_auc']:.4f}, "
        f"PR-AUC={test_metrics_tuned['pr_auc']:.4f}"
    )
    print("\nConfusion Matrix (tuned threshold):")
    print(confusion_matrix(y_test_arr, y_test_pred_tuned))
    print("\nClassification Report (tuned threshold):")
    print(classification_report(y_test_arr, y_test_pred_tuned, zero_division=0))

    joblib.dump(final_model, MODELS_DIR / "xgboost_model.pkl")

    p_mean, p_std = summarize(tuned_fold_metrics, "precision")
    r_mean, r_std = summarize(tuned_fold_metrics, "recall")
    auc_mean, auc_std = summarize(tuned_fold_metrics, "roc_auc")

    save_model_config(
        {
            "failure_threshold": failure_threshold,
            "high_risk_threshold": high_risk_threshold,
            "fn_cost": FN_COST,
            "fp_cost": FP_COST,
            "oof_total_cost": oof_cost,
            "cv_metrics_tuned": {
                "precision_mean": round(p_mean, 4),
                "precision_std": round(p_std, 4),
                "recall_mean": round(r_mean, 4),
                "recall_std": round(r_std, 4),
                "roc_auc_mean": round(auc_mean, 4),
                "roc_auc_std": round(auc_std, 4),
            },
            "temporal_validation_metrics": {
                k: round(v, 4) for k, v in temporal_metrics.items()
            },
            "test_metrics_tuned": {
                k: round(v, 4) for k, v in test_metrics_tuned.items()
            },
        }
    )

    print("\nXGBoost model and model_config.json saved successfully!")


if __name__ == "__main__":
    train_and_evaluate()
