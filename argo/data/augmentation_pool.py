"""Generated augmentation candidate pools for tabular governance.

Movie preset: synthesize candidates from high-confidence clean TRAINING rows
only (no validation / test / clean-reference access) using intra-class mixup and
SMOTE-style interpolation in the encoded feature space, with block-aware
constraints: one-hot language inherited from a parent, L2 renormalization of the
hashed title block, and numeric clipping to the observed clean domain. The pool
is built once and held fixed; the augment selector ranks and draws from it via
_select_from_aug_pool, keeping candidate generation decoupled from selection.
"""
import numpy as np


_NUMERIC_NAMES = ("budget", "duration", "year", "vote_count", "score")
_LANGUAGE_EQUIVALENTS = {
    "en": "English", "fr": "French", "es": "Spanish", "de": "German",
    "hi": "Hindi", "it": "Italian", "ja": "Japanese", "ko": "Korean",
    "ru": "Russian", "pt": "Portuguese", "da": "Danish", "ro": "Romanian",
    "id": "Indonesian", "th": "Thai", "he": "Hebrew", "ar": "Arabic",
    "hu": "Hungarian", "vi": "Vietnamese",
}


def _movie_semantic_language_pool(X, y, feature_names, pool_size, random_state):
    """Create train-only code/name counterparts (e.g. en <-> English)."""
    names = list(feature_names or [])
    if len(names) != X.shape[1]:
        return None, None, {}
    pos = {str(name): i for i, name in enumerate(names)}
    paired = np.asarray(X, dtype=np.float32).copy()
    eligible = np.zeros(len(X), dtype=bool)
    mappings_used = []
    for code, full in _LANGUAGE_EQUIVALENTS.items():
        src = pos.get("language=" + code)
        dst = pos.get("language=" + full)
        if src is None or dst is None:
            continue
        code_rows = X[:, src] > 0.5
        full_rows = X[:, dst] > 0.5
        paired[code_rows, src] = 0.0
        paired[code_rows, dst] = 1.0
        paired[full_rows, dst] = 0.0
        paired[full_rows, src] = 1.0
        eligible |= code_rows | full_rows
        mappings_used.append(f"{code}<->{full}")
    candidates = np.where(eligible)[0]
    if len(candidates) == 0:
        return None, None, {}
    rng = np.random.default_rng(random_state)
    take = rng.choice(candidates, size=min(int(pool_size), len(candidates)), replace=False)
    return paired[take], np.asarray(y, dtype=int)[take], {
        "method": "movie_language_semantic_pair_v1",
        "eligible_source_count": int(len(candidates)),
        "mappings_used": mappings_used,
    }


def _movie_blocks(feature_names, n_features):
    names = list(feature_names) if feature_names is not None else []
    if len(names) == n_features:
        title_idx = [i for i, n in enumerate(names) if str(n).startswith("title_hash_")]
        numeric_idx = [i for i, n in enumerate(names) if str(n) in _NUMERIC_NAMES]
        onehot_idx = [i for i in range(n_features) if i not in set(title_idx) | set(numeric_idx)]
    else:
        title_idx = list(range(min(96, n_features)))
        numeric_idx = list(range(max(0, n_features - 5), n_features))
        onehot_idx = [i for i in range(n_features) if i not in set(title_idx) | set(numeric_idx)]
    return (
        np.asarray(title_idx, dtype=int),
        np.asarray(onehot_idx, dtype=int),
        np.asarray(numeric_idx, dtype=int),
    )


def build_movie_aug_pool(
    X_train, y_train, model, oof=None, feature_names=None,
    pool_ratio=0.2, random_state=101, mixup_frac=0.5,
    minority_share=0.65, k_neighbors=5, oof_threshold=0.65,
    semantic_share=0.0,
):
    """Return (X_pool, y_pool, info) synthesized from clean-gated training rows."""
    X = np.asarray(X_train, dtype=np.float32)
    y = np.asarray(y_train, dtype=int)
    n, d = X.shape
    info = {"method": "movie_mixup_smote_v1", "random_state": int(random_state)}
    if n < 2:
        info["skip"] = "too_few_rows"
        return None, None, info

    proba = np.asarray(model.predict_proba(X), dtype=float)
    pred = proba.argmax(axis=1)
    conf = proba.max(axis=1)
    gating = "confidence>=0.85"
    if oof is not None and np.asarray(oof).shape == proba.shape:
        oof = np.asarray(oof, dtype=float)
        oof_pred = oof.argmax(axis=1)
        oof_conf = oof.max(axis=1)
        clean = np.where(
            (pred == y) & (oof_pred == y) & (oof_conf >= float(oof_threshold))
        )[0]
        gating = f"oof_consensus>={float(oof_threshold):.2f}"
    else:
        clean = np.where((pred == y) & (conf >= 0.85))[0]
    if len(clean) < 10:
        clean = np.arange(n)
        gating += "|fallback_all_train"

    title_idx, onehot_idx, numeric_idx = _movie_blocks(feature_names, d)
    cont_idx = np.concatenate([title_idx, numeric_idx])
    n_title = len(title_idx)

    num_clean = X[clean][:, numeric_idx].astype(float)
    num_lo = num_clean.min(axis=0)
    num_hi = num_clean.max(axis=0)

    classes = np.unique(y[clean])
    counts = np.asarray([int(np.sum(y[clean] == c)) for c in classes])
    pool_size = max(1, int(round(pool_ratio * n)))
    if float(semantic_share) >= 0.999:
        X_sem, y_sem, sem_info = _movie_semantic_language_pool(
            X, y, feature_names, pool_size, random_state,
        )
        if X_sem is not None:
            info.update(sem_info)
            info.update({"pool_size": int(len(y_sem)), "pool_ratio": float(pool_ratio),
                         "semantic_share": 1.0})
            return X_sem, y_sem, info
    alloc = {}
    if len(classes) == 1:
        alloc[int(classes[0])] = pool_size
    else:
        minority = int(classes[int(np.argmin(counts))])
        n_min = int(round(pool_size * minority_share))
        n_min = max(1, min(n_min, pool_size - (len(classes) - 1)))
        alloc[minority] = n_min
        others = [int(c) for c in classes if int(c) != minority]
        w = np.asarray([np.sum(y[clean] == c) for c in others], dtype=float)
        w = w / w.sum()
        rem = pool_size - n_min
        for i, c in enumerate(others):
            k_c = int(round((pool_size - n_min) * w[i])) if i < len(others) - 1 else rem
            alloc[c] = k_c
            rem -= k_c

    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(random_state)
    candidates, labels = [], []
    n_mixup = n_smote = 0
    for c in classes:
        c = int(c)
        n_c = int(alloc.get(c, 0))
        if n_c <= 0:
            continue
        src = clean[y[clean] == c]
        cont_src = X[src][:, cont_idx].astype(float)
        k = min(k_neighbors + 1, len(src))
        nn = NearestNeighbors(n_neighbors=k).fit(cont_src)
        _, ind = nn.kneighbors(cont_src)
        neighbors = ind[:, 1:] if k > 1 else ind[:, :0]
        n_mix = int(round(n_c * mixup_frac))
        for t in range(n_c):
            a_local = int(rng.integers(len(src)))
            a = int(src[a_local])
            if t < n_mix and len(src) >= 2:
                b_local = int(rng.integers(len(src)))
                while b_local == a_local:
                    b_local = int(rng.integers(len(src)))
                b = int(src[b_local])
                lam = float(np.clip(rng.beta(0.4, 0.4), 0.2, 0.8))
                cont_new = lam * cont_src[a_local] + (1.0 - lam) * cont_src[b_local]
                p = a if rng.random() < 0.5 else b
                n_mixup += 1
            else:
                if neighbors.shape[1] > 0:
                    b_local = int(neighbors[a_local, int(rng.integers(neighbors.shape[1]))])
                else:
                    b_local = a_local
                delta = float(rng.uniform(0.1, 0.9))
                cont_new = cont_src[a_local] + delta * (cont_src[b_local] - cont_src[a_local])
                p = a
                n_smote += 1
            row = X[a].copy()
            title_part = cont_new[:n_title]
            numeric_part = cont_new[n_title:]
            norm = float(np.linalg.norm(title_part))
            row[title_idx] = title_part / norm if norm > 1e-8 else X[a, title_idx]
            row[numeric_idx] = np.clip(numeric_part, num_lo, num_hi).astype(np.float32)
            if len(onehot_idx):
                row[onehot_idx] = X[p, onehot_idx]
            candidates.append(row)
            labels.append(c)

    if not candidates:
        info["skip"] = "no_candidates"
        return None, None, info

    X_pool = np.asarray(candidates, dtype=np.float32)
    y_pool = np.asarray(labels, dtype=int)
    info.update({
        "pool_size": int(len(y_pool)),
        "clean_source_count": int(len(clean)),
        "gating": gating,
        "class_allocation": {str(k): int(v) for k, v in alloc.items()},
        "pool_class_counts": {str(c): int(np.sum(y_pool == c)) for c in np.unique(y_pool)},
        "mixup_count": int(n_mixup),
        "smote_count": int(n_smote),
        "blocks": {"title": int(n_title), "onehot": int(len(onehot_idx)), "numeric": int(len(numeric_idx))},
        "pool_ratio": float(pool_ratio),
        "minority_share": float(minority_share),
        "oof_threshold": float(oof_threshold),
    })
    return X_pool, y_pool, info


def maybe_build_generated_aug_pool(dataset, model, stage1_cache=None):
    """Attach a generated pool to the movie dataset once; no-op otherwise."""
    if getattr(dataset, "name", None) != "movie":
        return None
    if str(getattr(dataset, "modality", "tabular")).lower() != "tabular":
        return None
    if getattr(dataset, "X_aug_pool", None) is not None:
        return None
    md = getattr(dataset, "metadata", None)
    if md is None:
        md = {}
        dataset.metadata = md
    if md.get("augmentation_pool_derived_from_train"):
        return None
    try:
        from argo.selectors.oof_consensus import get_oof_probabilities
        oof = get_oof_probabilities(dataset)
    except Exception:
        oof = None
    cfg = dict(md.get("movie_augmentation_config") or {})
    X_pool, y_pool, info = build_movie_aug_pool(
        dataset.X_train, dataset.y_train, model, oof=oof,
        feature_names=getattr(dataset, "feature_names", None),
        pool_ratio=float(cfg.get("pool_ratio", 0.20)),
        minority_share=float(cfg.get("minority_share", 0.65)),
        mixup_frac=float(cfg.get("mixup_frac", 0.50)),
        oof_threshold=float(cfg.get("oof_threshold", 0.65)),
        semantic_share=float(cfg.get("semantic_share", 0.0)),
    )
    if X_pool is None or len(y_pool) == 0:
        return None
    dataset.X_aug_pool = X_pool
    dataset.y_aug_pool = y_pool
    dataset.y_aug_pool_clean = None
    md["augmentation_pool_derived_from_train"] = True
    md["augmentation_pool_generation"] = "movie_mixup_smote_v1"
    md["augmentation_pool_info"] = info
    return info
