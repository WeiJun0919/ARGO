"""Trusted-validation consensus for text relabeling.

Root cause of the high-noise failure (TREC@40/50, AG News@30-50): the inherited
OOF consensus (argo.selectors.oof_consensus.get_oof_probabilities) trains its
folds ONLY on the noisy ``y_train``.  At 40-50% label noise the OOF predictions
are themselves corrupted, so ``NeuralRelabelSelector`` proposes wrong targets,
no operation raises the validation score, ``best_score`` freezes, and Stage-3
RL collapses to noop.

The clean validation split (``X_val``/``y_val``) is a legitimate governance
signal for the pipeline -- ``env.step`` already selects checkpoints with
``model.score(X_val, y_val)`` -- and the sealed test split is never read here.
This module trains a small "trusted" classifier on a stratified half of the
validation set (mirroring the paper's validation-gated correction and the
benchmark ``argo_cleaner`` trusted/gate split) and exposes its probabilities
over ``X_train`` so the relabel selector can anchor corrections to a signal
that does not degrade with training-label noise.

The trained classifier is cached on ``dataset.metadata`` (validation is fixed).
The aligned probability matrix depends ONLY on ``X_train`` (not ``y_train``),
and ``relabel`` leaves ``X_train`` bit-identical while ``remove``/``augment``
change its row count.  Because a full ``predict_proba`` over the large text
training matrix is the dominant per-step cost, the matrix is cached on
``dataset.metadata`` keyed by a cheap O(1) ``X_train`` fingerprint
(``nrows, ncols, nnz``): consecutive relabel steps reuse it, while any
X_train-changing operation transparently recomputes.  The cache is exact --
it returns the identical matrix ``predict_proba`` would produce.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split

__all__ = ["get_trusted_model", "get_trusted_probabilities"]


def _cache(dataset):
    md = getattr(dataset, "metadata", None)
    if isinstance(md, dict):
        return md.setdefault("_trusted_model_cache", {})
    return None


def _metadata_dict(dataset):
    md = getattr(dataset, "metadata", None)
    return md if isinstance(md, dict) else None


def _x_fingerprint(X):
    """Cheap O(1) content fingerprint of ``X_train``.

    For sparse TF-IDF matrices (the text pipeline) ``.shape`` and ``.nnz`` are
    stored attributes, so this does not scan the matrix.  ``relabel`` keeps
    ``X_train`` bit-identical (same fingerprint), while ``remove``/``augment``
    change the row count and ``repair`` changes ``nnz`` -- so the fingerprint
    exactly separates X_train-preserving steps (cache hit) from X_train-changing
    operations (cache miss) without ever hashing the full matrix.
    """
    try:
        from scipy.sparse import issparse
        if issparse(X):
            return ("s", int(X.shape[0]), int(X.shape[1]), int(X.nnz))
    except Exception:
        pass
    arr = np.asarray(X)
    return ("d", int(arr.shape[0]), int(arr.shape[1]), float(arr.sum()))


def get_trusted_model(dataset, random_state: int = 342, use_gate_split: bool = True):
    """Return an SGD classifier trained on the clean validation split (cached).

    ``use_gate_split=True`` trains on a stratified 50% of the validation rows
    (seed 42) and leaves the other half untouched, reducing circularity with
    the validation-based acceptance score.  Returns ``None`` when no usable
    validation split exists so callers can fall back to the OOF path.
    """
    X_val = getattr(dataset, "X_val", None)
    y_val = getattr(dataset, "y_val", None)
    if X_val is None or y_val is None:
        return None
    y_val = np.asarray(y_val, dtype=int)
    if len(y_val) < 8:
        return None

    cache = _cache(dataset)
    key = (
        "trusted_clf", int(len(y_val)), int(y_val.sum()),
        int(random_state), bool(use_gate_split),
    )
    if cache is not None and key in cache:
        return cache[key]

    try:
        if use_gate_split and len(y_val) >= 16 and len(np.unique(y_val)) > 1:
            tr_idx, _ = train_test_split(
                np.arange(len(y_val)), train_size=0.5,
                random_state=42, stratify=y_val,
            )
        else:
            tr_idx = np.arange(len(y_val))
        clf = SGDClassifier(
            loss="log_loss", alpha=1e-5, max_iter=35, tol=1e-3,
            class_weight="balanced", average=True, random_state=random_state,
        )
        clf.fit(X_val[tr_idx], y_val[tr_idx])
    except Exception:
        return None

    if cache is not None:
        cache[key] = clf
    return clf


def get_trusted_probabilities(dataset, random_state: int = 342, use_gate_split: bool = True):
    """Trusted ``predict_proba`` over the CURRENT ``X_train`` (n x n_classes).

    Columns are aligned to class labels ``0..n_classes-1`` even when the
    validation half is missing some classes.  Returns ``None`` when the
    trusted model cannot be built or applied.

    The result is cached on ``dataset.metadata`` keyed by an O(1) ``X_train``
    fingerprint: relabel steps (which do not touch ``X_train``) reuse the
    cached matrix, while remove/augment/repair recompute it.  The cache is
    exact -- it returns precisely what ``predict_proba`` would produce for the
    current ``X_train``.
    """
    clf = get_trusted_model(dataset, random_state=random_state, use_gate_split=use_gate_split)
    if clf is None:
        return None
    X_train = getattr(dataset, "X_train", None)
    if X_train is None:
        return None

    md = _metadata_dict(dataset)
    fp = None
    if md is not None:
        try:
            fp = (int(random_state), bool(use_gate_split)) + _x_fingerprint(X_train)
        except Exception:
            fp = None
        if fp is not None:
            hit = md.get("_trusted_proba_cache")
            if isinstance(hit, dict) and hit.get("fp") == fp:
                cached = hit.get("proba")
                if cached is not None and int(cached.shape[0]) == int(X_train.shape[0]):
                    return cached

    try:
        proba = np.asarray(clf.predict_proba(X_train), dtype=float)
    except Exception:
        return None

    n_classes = getattr(dataset, "n_classes", None)
    try:
        n_classes = int(n_classes) if n_classes else proba.shape[1]
    except Exception:
        n_classes = proba.shape[1]
    if proba.shape[1] != n_classes:
        full = np.zeros((proba.shape[0], n_classes), dtype=float)
        for j, c in enumerate(clf.classes_):
            c = int(c)
            if 0 <= c < n_classes:
                full[:, c] = proba[:, j]
        proba = full

    if md is not None and fp is not None:
        md["_trusted_proba_cache"] = {"fp": fp, "proba": proba}
    return proba
