"""Leakage-resistant training predictions for governance decisions.

Selectors must not decide that a training row is wrong merely because the same
model that fitted that row disagrees with it.  This module builds out-of-fold
probabilities using training data only and caches them for the current dataset
version.  Validation and test labels are never read.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import StratifiedKFold


def _version(dataset) -> int:
    metadata = getattr(dataset, "metadata", None) or {}
    return int(metadata.get("_governance_version", 0))


def get_oof_probabilities(
    dataset, random_state: int = 42, n_splits: int = 3,
    max_text_crossfit_rows: int = 20000,
):
    """Return class-aligned OOF probabilities, or ``None`` when unsupported."""
    modality = str(getattr(dataset, "modality", "tabular") or "tabular").lower()
    if modality in {"image", "cifar", "cifar10"}:
        return None

    y = np.asarray(dataset.y_train, dtype=int)
    if len(y) < 12:
        return None
    class_counts = np.bincount(y, minlength=int(np.max(y)) + 1)
    positive_counts = class_counts[class_counts > 0]
    if len(positive_counts) < 2 or int(positive_counts.min()) < 2:
        return None
    folds = max(2, min(int(n_splits), int(positive_counts.min())))

    metadata = getattr(dataset, "metadata", None)
    if metadata is None:
        dataset.metadata = {}
        metadata = dataset.metadata
    key = (len(y), _version(dataset), folds, int(random_state))
    cache = metadata.get("_oof_probability_cache")
    if isinstance(cache, dict) and cache.get("key") == key:
        cached = np.asarray(cache.get("probabilities"), dtype=float)
        if cached.shape[0] == len(y):
            return cached

    X = dataset.X_train
    n_classes = int(getattr(dataset, "n_classes", 0) or (np.max(y) + 1))
    probabilities = np.zeros((len(y), n_classes), dtype="float32")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)

    if modality == "text" and len(y) > int(max_text_crossfit_rows):
        # Large text matrices make full 3-fold fitting dominate the entire ARGO
        # run.  Draw a stratified training-only cross-fit pool. Rows outside the
        # pool are absent from every fitted fold and therefore receive the mean
        # of independent predictions; rows inside retain strict holdout-fold
        # predictions. Validation/test labels are never involved.
        rng = np.random.default_rng(random_state)
        sampled = []
        for label in np.flatnonzero(class_counts):
            label_idx = np.where(y == label)[0]
            quota = max(2, int(round(max_text_crossfit_rows * len(label_idx) / len(y))))
            sampled.extend(rng.choice(label_idx, size=min(quota, len(label_idx)), replace=False))
        crossfit_idx = np.asarray(sorted(set(sampled)), dtype=int)
        outside_mask = np.ones(len(y), dtype=bool)
        outside_mask[crossfit_idx] = False
        outside_idx = np.flatnonzero(outside_mask)
        outside_sum = np.zeros((len(outside_idx), n_classes), dtype="float64")
        split_source = splitter.split(np.zeros(len(crossfit_idx)), y[crossfit_idx])
    else:
        crossfit_idx = np.arange(len(y), dtype=int)
        outside_idx = np.array([], dtype=int)
        outside_sum = None
        split_source = splitter.split(np.zeros(len(y)), y)

    for fold, (fit_local, holdout_local) in enumerate(split_source):
        fit_idx = crossfit_idx[fit_local]
        holdout_idx = crossfit_idx[holdout_local]
        if modality == "text":
            estimator = SGDClassifier(
                loss="log_loss", alpha=1e-5, max_iter=80, tol=1e-4,
                class_weight="balanced", random_state=random_state + fold,
            )
        else:
            # Governance operations may temporarily introduce non-finite feature
            # values (for example, a repair selector can abstain with NaN).  Fit
            # the imputer on this fold's training rows only so OOF predictions
            # remain leakage-resistant, then apply the same transform to the
            # holdout and any outside rows.
            fit_X = np.asarray(X[fit_idx], dtype=np.float32).copy()
            holdout_X = np.asarray(X[holdout_idx], dtype=np.float32).copy()
            fit_X[~np.isfinite(fit_X)] = np.nan
            holdout_X[~np.isfinite(holdout_X)] = np.nan
            imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            fit_X = imputer.fit_transform(fit_X)
            holdout_X = imputer.transform(holdout_X)
            estimator = ExtraTreesClassifier(
                n_estimators=80, min_samples_leaf=2, max_features="sqrt",
                class_weight="balanced", n_jobs=-1,
                random_state=random_state + fold,
            )
        if modality == "text":
            fit_X = X[fit_idx]
            holdout_X = X[holdout_idx]
        estimator.fit(fit_X, y[fit_idx])
        fold_proba = estimator.predict_proba(holdout_X)
        for local_column, label in enumerate(estimator.classes_):
            probabilities[holdout_idx, int(label)] = fold_proba[:, local_column]
        if len(outside_idx):
            if modality == "text":
                outside_X = X[outside_idx]
            else:
                outside_X = np.asarray(X[outside_idx], dtype=np.float32).copy()
                outside_X[~np.isfinite(outside_X)] = np.nan
                outside_X = imputer.transform(outside_X)
            outside_proba = estimator.predict_proba(outside_X)
            for local_column, label in enumerate(estimator.classes_):
                outside_sum[:, int(label)] += outside_proba[:, local_column]

    if len(outside_idx):
        probabilities[outside_idx] = (outside_sum / float(folds)).astype("float32")

    row_sum = probabilities.sum(axis=1, keepdims=True)
    probabilities = probabilities / np.maximum(row_sum, 1e-8)
    metadata["_oof_probability_cache"] = {
        "key": key,
        "probabilities": probabilities,
        "base_version": _version(dataset),
        "refresh_interval": 20,
    }
    return probabilities

