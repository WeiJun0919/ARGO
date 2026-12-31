import numpy as np


def _has_clean_mask(dataset):
    return getattr(dataset, "protected_clean_mask", None) is not None


def _append_clean_mask(dataset, n_new):
    if _has_clean_mask(dataset):
        dataset.protected_clean_mask = np.concatenate([
            np.asarray(dataset.protected_clean_mask, dtype=bool),
            np.zeros(int(n_new), dtype=bool),
        ])


def _slice_raw_df(raw_df, keep):
    if raw_df is None:
        return None
    try:
        return raw_df.iloc[keep].reset_index(drop=True)
    except Exception:
        return raw_df


def apply_operation(dataset, action_name, indices, modifications):
    new_ds = dataset.copy()
    indices = np.asarray(indices, dtype=int)

    if action_name == "noop":
        return new_ds

    if new_ds.metadata is None:
        new_ds.metadata = {}
    old_cache = new_ds.metadata.get("_oof_probability_cache")
    new_version = int(
        new_ds.metadata.get("_governance_version", 0)
    ) + 1
    new_ds.metadata["_governance_version"] = new_version

    def carry_oof(probabilities):
        if not isinstance(old_cache, dict):
            new_ds.metadata.pop("_oof_probability_cache", None)
            return
        base_version = int(old_cache.get("base_version", new_version - 1))
        refresh_interval = int(old_cache.get("refresh_interval", 20))
        probabilities = np.asarray(probabilities)
        if new_version - base_version >= refresh_interval:
            new_ds.metadata.pop("_oof_probability_cache", None)
            return
        old_key = old_cache.get("key", (len(probabilities), 0, 3, 42))
        folds = int(old_key[2]) if len(old_key) > 2 else 3
        seed = int(old_key[3]) if len(old_key) > 3 else 42
        new_ds.metadata["_oof_probability_cache"] = {
            **dict(old_cache),
            "key": (len(probabilities), new_version, folds, seed),
            "probabilities": probabilities,
        }

    if action_name == "remove":
        keep = np.ones(len(new_ds.y_train), dtype=bool)
        keep[indices] = False
        new_ds.X_train = new_ds.X_train[keep]
        if getattr(new_ds, "X_train_clean", None) is not None:
            new_ds.X_train_clean = new_ds.X_train_clean[keep]
        new_ds.y_train = new_ds.y_train[keep]
        if new_ds.y_train_clean is not None:
            new_ds.y_train_clean = new_ds.y_train_clean[keep]
        for field in (
            "sample_ids_train",
            "noise_types_train",
            "noise_remaining_train",
            "noise_target_y_train",
            "noise_feature_mask_train",
            "noise_reference_X_train",
        ):
            values = getattr(new_ds, field, None)
            if values is not None:
                setattr(new_ds, field, values[keep])
        if _has_clean_mask(new_ds):
            new_ds.protected_clean_mask = np.asarray(new_ds.protected_clean_mask, dtype=bool)[keep]
        new_ds.raw_train_df = _slice_raw_df(new_ds.raw_train_df, keep)
        if isinstance(old_cache, dict) and len(old_cache.get("probabilities", [])) == len(keep):
            carry_oof(np.asarray(old_cache["probabilities"])[keep])
        else:
            new_ds.metadata.pop("_oof_probability_cache", None)
        return new_ds

    if action_name == "relabel":
        if len(indices) > 0:
            new_ds.y_train[indices] = modifications["new_labels"]
        if isinstance(old_cache, dict):
            carry_oof(old_cache.get("probabilities", []))
        else:
            new_ds.metadata.pop("_oof_probability_cache", None)
        return new_ds

    if action_name == "augment":
        aug_X = modifications.get("augmented_X")
        aug_y = modifications.get("augmented_y")
        if aug_X is None or aug_y is None or len(aug_y) == 0:
            return new_ds
        from scipy.sparse import issparse, vstack as sparse_vstack
        if issparse(new_ds.X_train) or issparse(aug_X):
            new_ds.X_train = sparse_vstack([new_ds.X_train, aug_X], format="csr")
        else:
            new_ds.X_train = np.vstack([new_ds.X_train, aug_X])
        if getattr(new_ds, "X_train_clean", None) is not None:
            clean_aug_X = modifications.get("augmented_X_clean", aug_X)
            if issparse(new_ds.X_train_clean) or issparse(clean_aug_X):
                new_ds.X_train_clean = sparse_vstack(
                    [new_ds.X_train_clean, clean_aug_X], format="csr",
                )
            else:
                new_ds.X_train_clean = np.vstack([new_ds.X_train_clean, clean_aug_X])
        new_ds.y_train = np.concatenate([new_ds.y_train, aug_y])
        if new_ds.y_train_clean is not None:
            clean_aug = modifications.get("augmented_y_clean", new_ds.y_train_clean[indices])
            new_ds.y_train_clean = np.concatenate([new_ds.y_train_clean, clean_aug])
        n_aug = len(aug_y)
        if new_ds.sample_ids_train is not None:
            # Augmented rows need stable, unique IDs.  Reusing the sentinel -1
            # made every generated row alias the same sample in manifest/noise
            # bookkeeping and in post-hoc provenance diagnostics.
            next_augmented_id = int(
                new_ds.metadata.get("_next_augmented_sample_id", -1)
            )
            existing_ids = np.asarray(new_ds.sample_ids_train)
            if existing_ids.size:
                negative_ids = existing_ids[existing_ids < 0]
                if negative_ids.size:
                    next_augmented_id = min(
                        next_augmented_id, int(negative_ids.min()) - 1,
                    )
            augmented_ids = np.arange(
                next_augmented_id,
                next_augmented_id - n_aug,
                -1,
                dtype=existing_ids.dtype,
            )
            new_ds.sample_ids_train = np.concatenate([
                new_ds.sample_ids_train,
                augmented_ids,
            ])
            new_ds.metadata["_next_augmented_sample_id"] = int(
                next_augmented_id - n_aug
            )
        if new_ds.noise_types_train is not None:
            new_ds.noise_types_train = np.concatenate([
                new_ds.noise_types_train,
                np.full(n_aug, "", dtype=object),
            ])
        if new_ds.noise_remaining_train is not None:
            new_ds.noise_remaining_train = np.concatenate([
                new_ds.noise_remaining_train,
                np.zeros(n_aug, dtype=bool),
            ])
        if new_ds.noise_target_y_train is not None:
            new_ds.noise_target_y_train = np.concatenate([
                new_ds.noise_target_y_train,
                np.full(n_aug, -1, dtype=new_ds.noise_target_y_train.dtype),
            ])
        if new_ds.noise_feature_mask_train is not None:
            new_ds.noise_feature_mask_train = np.vstack([
                new_ds.noise_feature_mask_train,
                np.zeros((n_aug, new_ds.noise_feature_mask_train.shape[1]), dtype=bool),
            ])
        if new_ds.noise_reference_X_train is not None:
            ref_aug = modifications.get("augmented_X_clean", aug_X)
            if issparse(new_ds.noise_reference_X_train) or issparse(ref_aug):
                new_ds.noise_reference_X_train = sparse_vstack(
                    [new_ds.noise_reference_X_train, ref_aug], format="csr",
                )
            else:
                new_ds.noise_reference_X_train = np.vstack([
                    new_ds.noise_reference_X_train, ref_aug,
                ])
        _append_clean_mask(new_ds, len(aug_y))
        source_indices = np.asarray(
            modifications.get("augmented_source_indices", []), dtype=int,
        )
        if (
            isinstance(old_cache, dict)
            and len(old_cache.get("probabilities", [])) == len(new_ds.y_train) - len(aug_y)
            and len(source_indices) == len(aug_y)
        ):
            old_probability = np.asarray(old_cache["probabilities"])
            carry_oof(np.vstack([old_probability, old_probability[source_indices]]))
        else:
            new_ds.metadata.pop("_oof_probability_cache", None)
        return new_ds

    if action_name == "repair":
        new_ds.metadata.pop("_oof_probability_cache", None)
        if len(indices) > 0:
            new_ds.X_train[indices] = modifications["repaired_X"]
            if getattr(new_ds, "X_train_clean", None) is not None and "repaired_X_clean" in modifications:
                new_ds.X_train_clean[indices] = modifications["repaired_X_clean"]
        return new_ds

    raise ValueError(f"Unknown action: {action_name}")
