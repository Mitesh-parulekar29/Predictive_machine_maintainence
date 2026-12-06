"""Shared preprocessing helpers for training and inference."""
import numpy as np


def to_dense(X):
    """Convert sparse or array-like preprocessor output into a float ndarray."""
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=float)
