from dataclasses import dataclass
import numpy as np
from sklearn.metrics import accuracy_score


@dataclass
class DataDiagnostics:
    label_noise_scores: np.ndarray
    outlier_scores: np.ndarray
    class_distribution: np.ndarray
    imbalance_score: float
    estimated_label_noise_ratio: float
    estimated_outlier_ratio: float


def _to_dense_safe(X):
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X)
    if X.ndim == 4 and (X.shape[1] == 3 or X.shape[-1] == 3):
        if X.shape[-1] == 3:
            X = X.transpose(0, 3, 1, 2)
        means = X.mean(axis=(2, 3))
        stds = X.std(axis=(2, 3))
        dx = np.abs(np.diff(X, axis=3)).mean(axis=(2, 3))
        dy = np.abs(np.diff(X, axis=2)).mean(axis=(2, 3))
        X = np.hstack([means, stds, dx, dy])
    elif X.ndim > 2:
        X = X.reshape(len(X), -1)
    return np.nan_to_num(X.astype(float), nan=0.0, posinf=0.0, neginf=0.0)


def _is_sparse(X):
    try:
        from scipy.sparse import issparse
        return bool(issparse(X))
    except Exception:
        return hasattr(X, "tocsr")


def _sparse_raw_outlier(X):
    """Row raw outlier scores (mean clipped robust-z) for sparse matrices.

    For a sparse column with nonzeros in <= n/2 rows the column median and
    MAD are both 0, so every nonzero cell has z >= 10 (clipped to 10) and
    every zero cell has z == 0.  Denser columns (rare for TF-IDF) are
    handled exactly from their dense column values.
    """
    Xc = X.tocsr()
    n, d = Xc.shape
    if d == 0 or n == 0:
        return np.zeros(max(n, 0), dtype=float)
    row_nnz = np.diff(Xc.indptr).astype(float)
    col_nnz = np.bincount(Xc.indices, minlength=d)
    special = np.flatnonzero(col_nnz > n // 2)
    raw = 10.0 * row_nnz / d
    if len(special):
        Xs = Xc[:, special].tocsr()
        special_row_nnz = np.diff(Xs.indptr).astype(float)
        vals = np.asarray(Xs.todense(), dtype=float)
        med = np.median(vals, axis=0)
        mad = np.median(np.abs(vals - med), axis=0) + 1e-8
        z = np.abs((vals - med) / mad)
        spec = np.minimum(z, 10.0).sum(axis=1)
        raw = (10.0 * (row_nnz - special_row_nnz) + spec) / d
    return raw


def compute_diagnostics(X, y, model=None, random_state=42, model_X=None):
    n_classes = int(np.max(y) + 1)
    class_distribution = np.bincount(y, minlength=n_classes) / max(len(y), 1)
    imbalance_score = float(class_distribution.max() - class_distribution.min())

    if _is_sparse(X):
        raw = _sparse_raw_outlier(X)
    else:
        Xd = _to_dense_safe(X)
        med = np.median(Xd, axis=0)
        mad = np.median(np.abs(Xd - med), axis=0) + 1e-8
        z = np.abs((Xd - med) / mad)
        raw = np.mean(np.minimum(z, 10.0), axis=1)
    outlier_scores = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)

    if model is not None and hasattr(model, "predict_proba"):
        # Robust statistics may intentionally use only repairable/continuous
        # columns, while the downstream model still receives all features.
        proba = model.predict_proba(X if model_X is None else model_X)
        confidence = proba.max(axis=1)
        pred = proba.argmax(axis=1)
        label_noise_scores = np.where(pred != y, confidence, 1 - confidence)
    else:
        label_noise_scores = np.zeros(len(y), dtype=float)

    return DataDiagnostics(
        label_noise_scores=label_noise_scores,
        outlier_scores=outlier_scores,
        class_distribution=class_distribution,
        imbalance_score=imbalance_score,
        estimated_label_noise_ratio=float((label_noise_scores > 0.7).mean()),
        estimated_outlier_ratio=float((outlier_scores > 0.75).mean()),
    )


def validation_accuracy(model, X_val, y_val):
    return float(accuracy_score(y_val, model.predict(X_val)))
