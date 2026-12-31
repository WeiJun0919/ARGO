"""Parallel Stage-I selector warmup after shared ILDE detection."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple


def _image_modality(modality: str | None) -> bool:
    m = str(modality or "tabular").lower()
    return m in {"image", "cifar", "cifar10", "cifar100"}


def _warmup_one_selector(
    name: str,
    stage1_cache: Dict[str, Any],
    dataset,
    model,
    epochs: int,
) -> Tuple[str, Any, Dict[str, Any] | None]:
    from argo.selectors.ide_module import warmup_selector_from_stage1_cache
    from argo.selectors.modality_aware_selectors import build_selectors_for_dataset

    _, selectors, _ = build_selectors_for_dataset(dataset)
    if name not in selectors:
        raise KeyError(f"unknown selector {name}")
    sel = selectors[name]
    result = warmup_selector_from_stage1_cache(
        selector=sel,
        stage1_cache=stage1_cache,
        dataset=dataset,
        model=model,
        epochs=epochs,
        verbose=False,
    )
    return name, sel, result


def _warmup_one_selector_star(args):
    return _warmup_one_selector(*args)


def parallel_selector_warmups(
    names: List[str],
    stage1_cache: Dict[str, Any],
    dataset,
    model,
    epochs: int,
    workers: int,
) -> List[Tuple[str, Any, Dict[str, Any] | None]]:
    """Run selector warmups concurrently. Returns (name, trained_selector, result) tuples."""
    workers = max(1, min(int(workers), len(names)))
    modality = getattr(dataset, "modality", None)
    force_proc = os.environ.get("ARGO_STAGE1_FORCE_PROCESSES", "") == "1"
    use_threads = (
        not force_proc
        and (_image_modality(modality) or os.environ.get("ARGO_STAGE1_FORCE_THREADS", "") == "1")
    )
    jobs = [(name, stage1_cache, dataset, model, epochs) for name in names]

    results: List[Tuple[str, Any, Dict[str, Any] | None]] = []
    if workers <= 1 or len(names) <= 1:
        for job in jobs:
            results.append(_warmup_one_selector(*job))
        return results

    pool_workers = workers
    if use_threads:
        executor = ThreadPoolExecutor(max_workers=pool_workers)
    else:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        executor = ProcessPoolExecutor(max_workers=pool_workers, mp_context=ctx)

    with executor as ex:
        futures = [ex.submit(_warmup_one_selector_star, job) for job in jobs]
        for fut in as_completed(futures):
            results.append(fut.result())

    order = {name: i for i, name in enumerate(names)}
    results.sort(key=lambda row: order.get(row[0], 999))
    return results