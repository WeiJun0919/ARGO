"""Stage I bootstrap via short downstream fit + lowest per-sample loss (no ILDE/ED2)."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from argo.selectors.ide_module import attach_shared_stage1_warmup_features, build_pseudo_label_pairs


def run_stage1_low_loss_warmup(
    dataset,
    model,
    selectors: Dict[str, Any],
    *,
    warmup_epochs: int = 6,
    stage1_classifier_epochs: int = 5,
    stage1_downstream_epoch_ratio: float = 0.30,
    stage1_governance_epochs: int = 30,
    summarize_selector_log: Optional[Callable[[Any], Any]] = None,
) -> Tuple[dict, np.ndarray]:
    """Build low_loss cache, warm selectors, return (stage1_log, clean_indices)."""
    modality = str(getattr(dataset, "modality", "tabular") or "tabular").lower()
    if modality != "text":
        raise ValueError("Text Fixed only")
    X_train = dataset.X_train
    y_train = np.asarray(dataset.y_train, dtype=int)
    if len(y_train) == 0:
        raise ValueError("low_loss Stage I requires non-empty training data")

    clf_epochs = int(stage1_classifier_epochs)
    warm_model = deepcopy(model)
    warm_model._text_ensemble = None
    warm_model.model = warm_model._make_text_model().set_params(max_iter=clf_epochs, tol=None)
    warm_model.model.fit(X_train, y_train)
    if not np.array_equal(warm_model.model.classes_, np.arange(dataset.n_classes)):
        raise ValueError("Text loss requires all contiguous class IDs")
    losses = np.asarray(warm_model.losses(X_train, y_train), dtype=float).reshape(-1)
    if len(losses) != len(y_train):
        raise ValueError("classifier returned a per-sample loss array with the wrong length")
    losses = np.nan_to_num(losses, nan=np.inf, posinf=np.inf, neginf=-np.inf)

    top_k_ratio = 0.30
    n_clean = max(1, int(np.floor(len(y_train) * top_k_ratio)))
    clean_indices = np.argsort(losses, kind="stable")[:n_clean]
    training_epochs = max(1, int(warmup_epochs))

    warmup_items = [
        (name, selector)
        for name, selector in selectors.items()
        if hasattr(selector, "warmup_from_stage1_cache")
    ]
    unsupported = [
        name
        for name, selector in selectors.items()
        if (hasattr(selector, "warmup") or hasattr(selector, "warmup_from_stage1_cache"))
        and not hasattr(selector, "warmup_from_stage1_cache")
    ]
    if unsupported:
        raise RuntimeError(
            "low_loss Stage I refuses detector-based fallback for selectors: "
            + ", ".join(sorted(unsupported))
        )

    pair_batches = []
    pair_counts = []
    base_seed = int(getattr(model, "random_state", 42))
    n_classes = int(dataset.n_classes)
    for epoch in range(training_epochs):
        if epoch % 2 != 0 and epoch != training_epochs - 1:
            continue
        pairs = build_pseudo_label_pairs(
            X=X_train,
            y=y_train,
            clean_indices=clean_indices,
            n_classes=n_classes,
            random_state=base_seed + epoch,
        )
        pair_batches.append({"epoch": int(epoch), "pairs": pairs, "n_pairs": int(len(pairs))})
        pair_counts.append(int(len(pairs)))

    stage1_cache = {
        "stage": "stage_1_low_loss_bootstrap",
        "epochs": training_epochs,
        "modality": modality,
        "is_tabular": False,
        "ed2_active": False,
        "ilde_active": False,
        "ed2_results": None,
        "n_clean_samples_mean": float(n_clean),
        "n_pairs_mean": float(np.mean(pair_counts)) if pair_counts else 0.0,
        "pair_counts": pair_counts,
        "stage1_detection_runs": 0,
        "clean_selection": {
            "strategy": "lowest_per_sample_training_loss",
            "classifier": type(warm_model.model).__name__,
            "classifier_epochs": clf_epochs,
            "actual_epochs": int(warm_model.model.n_iter_),
            "loss": "log_loss",
            "candidate_ratio": top_k_ratio,
            "selected_count": int(n_clean),
            "selected_mean_loss": float(np.mean(losses[clean_indices])),
            "selected_median_loss": float(np.median(losses[clean_indices])),
            "all_training_mean_loss": float(np.mean(losses)),
        },
        "_final_clean_indices": clean_indices,
        "_pseudo_pair_batches": pair_batches,
    }
    attach_shared_stage1_warmup_features(stage1_cache, dataset, warm_model)

    warmed = []
    warmup_results = {}
    _sum = summarize_selector_log or (lambda r: r)
    for name, selector in warmup_items:
        result = selector.warmup_from_stage1_cache(
            stage1_cache,
            dataset,
            warm_model,
            epochs=training_epochs,
            verbose=False,
        )
        warmed.append(name)
        if isinstance(result, dict):
            result = dict(result)
            result["stage"] = "stage_1_low_loss_selector_warmup"
            warmup_results[name] = _sum(result)

    log = {
        "stage": "stage_1_low_loss_warmup",
        "epochs": training_epochs,
        "shared_detection_cache": False,
        "stage1_detection_runs": 0,
        "detector_modules_invoked": [],
        "stage1_shared_pair_warmup": bool(stage1_cache.get("_shared_pair_warmup")),
        "stage1_selector_parallel_workers": 0,
        "warmed_selectors": warmed,
        "warmup_results": warmup_results,
        "clean_selection": stage1_cache["clean_selection"],
        "clean_indices_from_warmup": int(n_clean),
    }
    return log, clean_indices

if __name__ == "__main__":
    import sys
    import argo.selectors.stage1_low_loss as stage1
    from run_fixed_argo_common import main
    # This override lives only in the text runner process.
    stage1.run_stage1_low_loss_warmup = run_stage1_low_loss_warmup
    sys.argv.extend(["--modality", "text", "--stage1-selection", "low_loss"])
    main(default_modality="text")
