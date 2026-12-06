"""Generate TreeSHAP explanations using XGBoost native pred_contribs (Numba-free)."""

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_config import MODELS_DIR


def _compute_shap_native(model: xgb.XGBClassifier, sample_df: pd.DataFrame) -> np.ndarray:
    """Compute exact TreeSHAP values via XGBoost C++ booster without Numba DLLs."""
    dmatrix = xgb.DMatrix(sample_df.to_numpy(), feature_names=list(sample_df.columns))
    contribs = model.get_booster().predict(dmatrix, pred_contribs=True)
    return contribs[:, :-1]


def _plot_importance_bar(shap_matrix: np.ndarray, feature_names: list[str], out_path: Path) -> None:
    """Save horizontal bar chart of mean absolute TreeSHAP values."""
    mean_abs = np.abs(shap_matrix).mean(axis=0)
    order = np.argsort(mean_abs)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([feature_names[i] for i in order], mean_abs[order], color="#1f77b4")
    ax.set_xlabel("Mean |SHAP value| (impact on log-odds)")
    ax.set_title("XGBoost Global Feature Importance (TreeSHAP)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def _plot_summary_beeswarm(
    shap_matrix: np.ndarray, sample_df: pd.DataFrame, out_path: Path
) -> None:
    """Save SHAP value distribution plot colored by normalized feature magnitude."""
    mean_abs = np.abs(shap_matrix).mean(axis=0)
    order = np.argsort(mean_abs)
    rng = np.random.default_rng(42)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for y_pos, feat_idx in enumerate(order):
        vals = sample_df.iloc[:, feat_idx].to_numpy(dtype=float)
        vmin, vmax = np.min(vals), np.max(vals)
        norm_vals = (vals - vmin) / (vmax - vmin) if vmax > vmin else np.zeros_like(vals)
        jitter = rng.uniform(-0.22, 0.22, size=len(vals))
        sc = ax.scatter(
            shap_matrix[:, feat_idx],
            np.full_like(vals, y_pos, dtype=float) + jitter,
            c=norm_vals,
            cmap="coolwarm",
            s=14,
            alpha=0.75,
            edgecolors="none",
        )

    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=0.9)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([sample_df.columns[i] for i in order])
    ax.set_xlabel("SHAP value (impact on failure log-odds)")
    ax.set_title("XGBoost TreeSHAP Summary Plot")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Normalized feature value")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def generate_explanations(backend: str = "native", sample_size: int = 500) -> None:
    """Compute TreeSHAP explanations and save summary and importance figures."""
    model = joblib.load(MODELS_DIR / "xgboost_model.pkl")
    X_test = joblib.load(MODELS_DIR / "X_test.pkl")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")

    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    X_test_arr = X_test.toarray() if hasattr(X_test, "toarray") else X_test
    X_test_df = pd.DataFrame(X_test_arr, columns=feature_names)

    sample = X_test_df.sample(n=min(sample_size, len(X_test_df)), random_state=42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if backend == "shap":
        import shap  # Imported only when explicitly requested on unrestricted hosts.

        explainer = shap.TreeExplainer(model)
        shap_values = explainer(sample)
        plt.figure()
        shap.summary_plot(shap_values, sample, show=False)
        plt.tight_layout()
        plt.savefig(MODELS_DIR / "shap_summary.png", bbox_inches="tight")
        plt.close()

        plt.figure()
        shap.summary_plot(shap_values, sample, plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(MODELS_DIR / "shap_importance.png", bbox_inches="tight")
        plt.close()
    else:
        shap_matrix = _compute_shap_native(model, sample)
        _plot_summary_beeswarm(shap_matrix, sample, MODELS_DIR / "shap_summary.png")
        _plot_importance_bar(shap_matrix, feature_names, MODELS_DIR / "shap_importance.png")

    print(f"SHAP explanation completed using '{backend}' backend!")
    print("Saved: models/shap_summary.png")
    print("Saved: models/shap_importance.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate TreeSHAP plots for XGBoost.")
    parser.add_argument(
        "--backend",
        choices=["native", "shap"],
        default="native",
        help="TreeSHAP backend ('native' uses XGBoost C++ pred_contribs without Numba).",
    )
    args = parser.parse_args()
    generate_explanations(backend=args.backend)
