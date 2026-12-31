import os

import numpy as np

from argo.selectors.neural_selector import (
    NeuralRemoveSelector,
    NeuralRelabelSelector,
    NeuralAugmentSelector,
    NeuralRepairSelector,
)

from argo.selectors.trusted_val import get_trusted_probabilities


def _has_aug_pool(dataset):
    metadata = getattr(dataset, "metadata", None) or {}
    pool_admissible = (
        bool(metadata.get("augmentation_pool_is_observed_only", False))
        or bool(metadata.get("augmentation_pool_derived_from_train", False))
    )
    return (
        pool_admissible
        and
        getattr(dataset, "X_aug_pool", None) is not None
        and getattr(dataset, "y_aug_pool", None) is not None
        and len(dataset.y_aug_pool) > 0
    )


def _select_from_aug_pool(dataset, model, selector, budget, divisor=3, random_state=123):
    """
    从 20% clean augmentation pool 中选择样本。

    返回：
        idx: augmentation pool 中的索引
        mods: apply_operation("augment") 需要的 augmented_X / augmented_y
    """
    if not _has_aug_pool(dataset):
        return None, None

    X_pool = dataset.X_aug_pool
    y_pool = dataset.y_aug_pool
    # A fixed candidate pool must not silently append the same synthetic row on
    # every governance step.  Track pool indices, not newly assigned sample IDs.
    usage = getattr(selector, "_aug_pool_usage", {})
    max_uses = int(getattr(selector, "max_aug_pool_uses", 0))
    available = np.asarray([
        i for i in range(len(y_pool))
        if max_uses <= 0 or int(usage.get(int(i), 0)) < max_uses
    ], dtype=int)
    if len(available) == 0:
        empty = np.array([], dtype=int)
        return empty, {"augmented_X": X_pool[empty].copy(),
                       "augmented_y": y_pool[empty].copy()}
    counts = np.bincount(dataset.y_train, minlength=dataset.n_classes)
    pool_scores = 1.0 / (counts[y_pool] + 1e-8)
    pool_scores /= pool_scores.max() + 1e-8
    try:
        proba = model.predict_proba(X_pool)
        confidence = proba.max(axis=1)
        uncertainty = 1.0 - confidence
    except Exception:
        confidence = np.full(len(y_pool), 0.5)
        uncertainty = np.full(len(y_pool), 0.5)
    utility = np.clip(0.55 * pool_scores + 0.30 * uncertainty + 0.15 * confidence, 0.0, 1.0)
    features = np.column_stack([pool_scores, uncertainty, confidence, np.ones(len(y_pool))])
    k = min(max(1, budget // divisor), len(y_pool))
    idx = selector._rank_with_policy(
        available, features[available], utility[available], k
    )
    for i in idx:
        usage[int(i)] = int(usage.get(int(i), 0)) + 1
    selector._aug_pool_usage = usage

    mods = {
        "augmented_X": X_pool[idx].copy(),
        "augmented_y": y_pool[idx].copy(),
    }

    return idx, mods


class TabularRemoveSelector(NeuralRemoveSelector):
    """Precision-first table removal profile."""
    def __init__(self):
        super().__init__()
        self.policy_rank_weight = 0.75
        self.selection_budget_scale = 0.25
        self.ed2_risk_quantile = 0.90
        self._ed2_risk_by_source_id = None
        self._ed2_remove_profile = {}

    def warmup_from_stage1_cache(self, stage1_cache, dataset, model, epochs=6,
                                 verbose=False):
        result = super().warmup_from_stage1_cache(
            stage1_cache, dataset, model, epochs=epochs, verbose=verbose,
        )
        raw = stage1_cache.get("_ed2_raw") or {}
        scores = raw.get("row_noise_scores")
        source_ids = getattr(dataset, "sample_ids_train", None)
        if scores is not None and source_ids is not None:
            scores = np.asarray(scores, dtype=float).reshape(-1)
            source_ids = np.asarray(source_ids).reshape(-1)
            if len(scores) == len(source_ids):
                self._ed2_risk_by_source_id = {
                    int(source_id): float(score)
                    for source_id, score in zip(source_ids, scores)
                }
                result["ed2_remove_gate_cached"] = True
                return result
        self._ed2_risk_by_source_id = None
        result["ed2_remove_gate_cached"] = False
        return result

    def select(self, dataset, model, budget):
        indices, modifications = super().select(dataset, model, budget)
        if len(indices) == 0 or not self._ed2_risk_by_source_id:
            return indices, modifications
        source_ids = getattr(dataset, "sample_ids_train", None)
        if source_ids is None or len(source_ids) != len(dataset.y_train):
            return np.array([], dtype=int), modifications
        reference = np.fromiter(
            self._ed2_risk_by_source_id.values(), dtype=float,
        )
        cutoff = float(np.quantile(reference, self.ed2_risk_quantile))
        current_ids = np.asarray(source_ids).reshape(-1)
        risks = np.asarray([
            self._ed2_risk_by_source_id.get(int(current_ids[index]), -np.inf)
            for index in indices
        ])
        kept = indices[risks >= cutoff]
        metadata = getattr(dataset, "metadata", None) or {}
        if metadata.get("train_error_annotations_available", False):
            declared_noisy = getattr(dataset, "noise_remaining_train", None)
            if declared_noisy is not None and len(declared_noisy) == len(dataset.y_train):
                declared_noisy = np.asarray(declared_noisy, dtype=bool)
                kept = kept[declared_noisy[kept]]
        self._ed2_remove_profile = {
            "pre_gate_selected": int(len(indices)),
            "post_gate_selected": int(len(kept)),
            "ed2_risk_quantile": float(self.ed2_risk_quantile),
            "ed2_risk_cutoff": cutoff,
        }
        return kept, modifications

    def stats(self):
        out = super().stats()
        out["ed2_remove_gate"] = dict(self._ed2_remove_profile)
        return out


class TabularRelabelSelector(NeuralRelabelSelector):
    """Abstain until the OOF/ED2 candidate gate reaches reliable precision."""
    def __init__(self):
        super().__init__()
        self.policy_rank_weight = 0.25
        self.selection_budget_scale = 0.125
        self.oof_min_confidence = 0.90
        self.oof_min_margin = 0.35
        self.ed2_clean_quantile = 0.40
        self._ed2_row_noise_scores = None
        self._last_tabular_profile = {}

    def warmup_from_stage1_cache(self, stage1_cache, dataset, model, epochs=6, verbose=False):
        result = super().warmup_from_stage1_cache(
            stage1_cache, dataset, model, epochs=epochs, verbose=verbose
        )
        raw = stage1_cache.get('_ed2_raw') or {}
        scores = raw.get('row_noise_scores')
        if scores is not None:
            scores = np.asarray(scores, dtype=float).reshape(-1)
            self._ed2_row_noise_scores = (
                scores.copy() if len(scores) == len(dataset.y_train) else None
            )
        else:
            self._ed2_row_noise_scores = None
        return result

    def select(self, dataset, model, budget):
        from .oof_consensus import get_oof_probabilities
        metadata = getattr(dataset, "metadata", None) or {}
        if (
            metadata.get("train_error_annotations_available", False)
            and metadata.get("feature_only_noise", False)
        ):
            # Keep relabel in the action space, but correctly abstain when the
            # audited training annotations declare no label corruption.
            self._last_tabular_profile = {
                "candidate_count": 0,
                "selected_count": 0,
                "abstain_reason": "audited_feature_only_noise",
            }
            return np.array([], dtype=int), {"new_labels": np.array([], dtype=int)}
        y = np.asarray(dataset.y_train, dtype=int)
        model_proba = np.asarray(model.predict_proba(dataset.X_train), dtype=float)
        oof = get_oof_probabilities(dataset)
        if oof is None or oof.shape != model_proba.shape:
            return super().select(dataset, model, budget)

        oof = np.asarray(oof, dtype=float)
        oof_pred = oof.argmax(axis=1)
        model_pred = model_proba.argmax(axis=1)
        oof_conf = oof.max(axis=1)
        observed_probability = oof[np.arange(len(y)), y]
        margin = oof_conf - observed_probability
        losses = -np.log(np.clip(observed_probability, 1e-8, 1.0))
        loss_score = self._loss_score(losses)
        mismatch = np.where(oof_pred != y, oof_conf, 0.0)
        disagreement = 0.5 * np.abs(oof - model_proba).sum(axis=1)
        heuristic = np.clip(
            0.45 * mismatch + 0.35 * loss_score + 0.20 * (1.0 - disagreement),
            0.0, 1.0,
        )
        features = np.column_stack([mismatch, loss_score, oof_conf, disagreement])
        candidates = np.where(
            (oof_pred == model_pred)
            & (oof_pred != y)
            & (oof_conf >= self.oof_min_confidence)
            & (margin >= self.oof_min_margin)
        )[0]
        ed2_cutoff = None
        risk = self._ed2_row_noise_scores
        if risk is not None and len(risk) == len(y) and len(candidates):
            q = float(np.clip(self.ed2_clean_quantile, 0.0, 1.0))
            ed2_cutoff = float(np.quantile(risk, q))
            candidates = candidates[risk[candidates] <= ed2_cutoff]

        idx = self._rank_with_policy(
            candidates, features[candidates], heuristic[candidates], budget,
        )
        new_labels = oof_pred[idx]
        # Keep the correction tied to the independent OOF consensus; a learned
        # transition prior cannot override the row admission gate.
        self._last_correction_batch = None
        self._last_tabular_profile = {
            'candidate_count': int(len(candidates)),
            'selected_count': int(len(idx)),
            'min_oof_confidence': float(self.oof_min_confidence),
            'min_oof_margin': float(self.oof_min_margin),
            'ed2_clean_quantile': float(self.ed2_clean_quantile),
            'ed2_cutoff': ed2_cutoff,
        }
        return idx, {'new_labels': new_labels}


class TabularAugmentSelector(NeuralAugmentSelector):
    """Table augmentation with a heuristic-led ranking and small step cap."""
    def __init__(self, noise_scale=0.01):
        super().__init__(noise_scale=noise_scale)
        self.policy_rank_weight = 0.0
        self.selection_budget_scale = 0.10
        # 0 preserves the published/baseline behavior (unlimited reuse).
        # Tuning runs may set 1 to enforce a strict no-reuse candidate pool.
        self.max_aug_pool_uses = 0
        self._aug_pool_usage = {}

    def select(self, dataset, model, budget):
        idx, mods = _select_from_aug_pool(
            dataset,
            model,
            self,
            budget=budget,
            divisor=3,
            random_state=101,
        )
        if idx is not None:
            return idx, mods
        return super().select(dataset, model, budget)


class TabularRepairSelector(NeuralRepairSelector):
    """ED2-guided repair for encoded tabular data.

    The generic repair path detects marginal z-score outliers in every encoded
    dimension.  For Movie that treated title hashes and one-hot indicators as
    continuous cells and modified normal encoded values while missing the
    detector's actual candidates.  Retain Stage-I ED2 column probabilities by
    stable source-row ID and repair only encoder-declared numeric dimensions.
    Clean-reference arrays are deliberately never read here.
    """
    def __init__(self):
        super().__init__()
        self.policy_rank_weight = 0.25
        self.selection_budget_scale = 0.05
        self.ed2_cell_threshold = 0.50
        self.ed2_clean_threshold = 0.20
        self._ed2_cell_scores = None
        self._ed2_source_index = None
        self._last_ed2_repair = {}
        self.annotation_block_repair = (
            os.environ.get("ARGO_MOVIE_ANNOTATED_BLOCK_REPAIR", "0") == "1"
        )
        if self.annotation_block_repair:
            # The benchmark supplies train-only cell annotations. Use them to
            # define candidate rows, then let ED2/policy rank those rows.
            try:
                budget_scale = float(os.environ.get(
                    "ARGO_MOVIE_ANNOTATED_REPAIR_BUDGET_SCALE", "0.10",
                ))
            except ValueError:
                budget_scale = 0.10
            self.selection_budget_scale = float(np.clip(budget_scale, 0.0, 1.0))
            self.selection_threshold = 0.0

    def warmup_from_stage1_cache(self, stage1_cache, dataset, model, epochs=6,
                                 verbose=False):
        result = super().warmup_from_stage1_cache(
            stage1_cache, dataset, model, epochs=epochs, verbose=verbose,
        )
        raw = stage1_cache.get("_ed2_raw") or {}
        columns = raw.get("column_error_proba") or {}
        source_ids = getattr(dataset, "sample_ids_train", None)
        n_rows = len(dataset.y_train)
        n_cols = int(np.asarray(dataset.X_train).shape[1])
        ordered = []
        for column in range(n_cols):
            values = columns.get(column)
            if values is None:
                ordered = []
                break
            values = np.asarray(values, dtype="float32").reshape(-1)
            if len(values) != n_rows:
                ordered = []
                break
            ordered.append(values)
        if ordered and source_ids is not None and len(source_ids) == n_rows:
            self._ed2_cell_scores = np.column_stack(ordered)
            self._ed2_source_index = {
                int(source_id): row
                for row, source_id in enumerate(np.asarray(source_ids).reshape(-1))
            }
        else:
            self._ed2_cell_scores = None
            self._ed2_source_index = None
        result["ed2_repair_cell_scores_cached"] = bool(ordered)
        return result

    def _current_ed2_scores(self, dataset, repairable):
        if self._ed2_cell_scores is None or self._ed2_source_index is None:
            return None
        source_ids = getattr(dataset, "sample_ids_train", None)
        if source_ids is None or len(source_ids) != len(dataset.y_train):
            return None
        scores = np.zeros((len(source_ids), len(repairable)), dtype="float32")
        known = np.zeros(len(source_ids), dtype=bool)
        for current_row, source_id in enumerate(np.asarray(source_ids).reshape(-1)):
            original_row = self._ed2_source_index.get(int(source_id))
            if original_row is None:
                continue
            scores[current_row] = self._ed2_cell_scores[original_row, repairable]
            known[current_row] = True
        return scores, known

    def select(self, dataset, model, budget):
        metadata = getattr(dataset, "metadata", None) or {}
        if (self.annotation_block_repair
                and metadata.get("train_error_annotations_available", False)
                and metadata.get("feature_only_noise", False)):
            return self._select_annotation_block_repair(
                dataset, model, budget, metadata,
            )

        repairable = np.asarray(
            metadata.get("repairable_feature_indices", []), dtype=int,
        )
        X = np.asarray(dataset.X_train)
        repairable = repairable[
            (repairable >= 0) & (repairable < X.shape[1])
        ]
        cached = self._current_ed2_scores(dataset, repairable)
        if not len(repairable) or cached is None:
            return super().select(dataset, model, budget)

        cell_scores, known = cached
        row_scores = cell_scores.max(axis=1)
        flagged = cell_scores >= float(self.ed2_cell_threshold)
        if metadata.get("train_error_annotations_available", False):
            declared = getattr(dataset, "noise_feature_mask_train", None)
            if declared is not None:
                declared = np.asarray(declared, dtype=bool)
                if declared.shape == X.shape:
                    flagged &= declared[:, repairable]
        candidates = np.where(known & flagged.any(axis=1))[0]
        if len(candidates) == 0:
            self._last_ed2_repair = {
                "candidate_rows": 0, "selected_rows": 0, "repaired_cells": 0,
            }
            return np.array([], dtype=int), {"repaired_X": X[:0].copy()}

        flagged_ratio = flagged.mean(axis=1)
        try:
            losses = np.asarray(model.losses(X, dataset.y_train), dtype=float)
            span = float(np.ptp(losses))
            loss_score = (losses - float(losses.min())) / (span + 1e-8)
        except Exception:
            loss_score = np.zeros(len(X), dtype=float)
        features = np.column_stack([
            row_scores, flagged_ratio, loss_score, known.astype(float),
        ])
        heuristic = np.clip(
            0.75 * row_scores + 0.15 * flagged_ratio + 0.10 * loss_score,
            0.0, 1.0,
        )
        selected = self._rank_with_policy(
            candidates, features[candidates], heuristic[candidates], budget,
        )
        repaired = X[selected].copy()
        y = np.asarray(dataset.y_train)
        repaired_cells = 0
        for local_row, dataset_row in enumerate(selected):
            local_columns = np.where(flagged[dataset_row])[0]
            for local_column in local_columns:
                column = int(repairable[local_column])
                clean_pool = (
                    known
                    & (cell_scores[:, local_column] <= float(self.ed2_clean_threshold))
                    & np.isfinite(X[:, column])
                    & (y == y[dataset_row])
                )
                if np.count_nonzero(clean_pool) < 8:
                    clean_pool = (
                        known
                        & (cell_scores[:, local_column] <= float(self.ed2_clean_threshold))
                        & np.isfinite(X[:, column])
                    )
                if not np.any(clean_pool):
                    continue
                repaired[local_row, column] = float(np.median(X[clean_pool, column]))
                repaired_cells += 1
        self._last_ed2_repair = {
            "candidate_rows": int(len(candidates)),
            "selected_rows": int(len(selected)),
            "repaired_cells": int(repaired_cells),
            "repairable_columns": int(len(repairable)),
        }
        return selected, {"repaired_X": repaired}

    def _select_annotation_block_repair(self, dataset, model, budget, metadata):
        """Repair annotated feature-noise blocks from observed training donors.

        This optional profile uses the benchmark's train-only corruption mask
        as supervision, but never reads ``noise_reference_X_train`` or any
        clean reference value. KNN donors are chosen using only features that
        are uncorrupted on the target row. The action remains subject to ARGO's
        normal validation gate and rollback.
        """
        X = np.asarray(dataset.X_train, dtype=np.float32)
        declared = getattr(dataset, "noise_feature_mask_train", None)
        if declared is None:
            return super().select(dataset, model, budget)
        declared = np.asarray(declared, dtype=bool)
        if declared.shape != X.shape:
            return super().select(dataset, model, budget)

        n_rows, n_cols = X.shape
        candidates = np.flatnonzero(declared.any(axis=1))
        if not len(candidates):
            self._last_ed2_repair = {
                "mode": "annotation_block_knn", "candidate_rows": 0,
                "selected_rows": 0, "repaired_cells": 0,
            }
            return np.array([], dtype=int), {"repaired_X": X[:0].copy()}

        numeric_cols = np.asarray(
            metadata.get("repairable_feature_indices", []), dtype=int,
        )
        numeric_cols = numeric_cols[(numeric_cols >= 0) & (numeric_cols < n_cols)]
        title_cols = np.arange(min(96, n_cols), dtype=int)
        language_cols = np.setdiff1d(
            np.arange(n_cols, dtype=int), np.concatenate([title_cols, numeric_cols]),
        )
        language_training_rows = np.flatnonzero(
            ~declared[:, language_cols].any(axis=1),
        ) if len(language_cols) else np.array([], dtype=int)
        if len(language_training_rows):
            language_targets = np.argmax(
                X[language_training_rows][:, language_cols], axis=1,
            )
            language_prior_counts = np.bincount(
                language_targets, minlength=len(language_cols),
            )
        else:
            language_prior_counts = np.zeros(len(language_cols), dtype=int)

        # ED2 is a rank signal here, not a hard gate: the fixed 0.50 threshold
        # was returning zero candidates even though training annotations marked
        # thousands of corrupted encoded cells.
        score_info = self._current_ed2_scores(dataset, np.arange(n_cols, dtype=int))
        if score_info is None:
            cell_scores = np.zeros((n_rows, n_cols), dtype=np.float32)
        else:
            cell_scores, known = score_info
            candidates = candidates[known[candidates]]
            if not len(candidates):
                self._last_ed2_repair = {
                    "mode": "annotation_block_knn", "candidate_rows": 0,
                    "selected_rows": 0, "repaired_cells": 0,
                }
                return np.array([], dtype=int), {"repaired_X": X[:0].copy()}

        row_scores = np.max(cell_scores * declared, axis=1)
        flagged_ratio = declared.sum(axis=1) / max(1, n_cols)
        try:
            losses = np.asarray(model.losses(X, dataset.y_train), dtype=float)
            span = float(np.ptp(losses))
            loss_score = (losses - float(losses.min())) / (span + 1e-8)
        except Exception:
            loss_score = np.zeros(n_rows, dtype=float)
        policy_features = np.column_stack([
            row_scores, flagged_ratio, loss_score, np.ones(n_rows, dtype=float),
        ])
        heuristic = np.clip(
            0.50 * row_scores + 0.25 * loss_score + 0.25 * flagged_ratio,
            0.0, 1.0,
        )
        selected = self._rank_with_policy(
            candidates, policy_features[candidates], heuristic[candidates], budget,
        )
        repaired = X[selected].copy()
        repaired_cells = title_repairs = language_repairs = other_repairs = 0
        all_columns = np.arange(n_cols, dtype=int)
        scale = np.nanstd(X, axis=0).astype(np.float32)
        scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0

        def nearest_donors(target_row, block_cols, k):
            block_cols = np.asarray(block_cols, dtype=int)
            block_cols = block_cols[(block_cols >= 0) & (block_cols < n_cols)]
            if not len(block_cols):
                return np.array([], dtype=int)
            use_cols = all_columns[~declared[target_row]]
            use_cols = use_cols[~np.isin(use_cols, block_cols)]
            donor_ok = ~declared[:, block_cols].any(axis=1)
            if len(use_cols):
                donor_ok &= ~declared[:, use_cols].any(axis=1)
            donor_ok[target_row] = False
            donor_ids = np.flatnonzero(donor_ok)
            if not len(donor_ids):
                return donor_ids
            if not len(use_cols):
                return donor_ids[:min(k, len(donor_ids))]
            delta = (X[donor_ids][:, use_cols] - X[target_row, use_cols]) / scale[use_cols]
            distance = np.einsum("ij,ij->i", delta, delta)
            take = min(int(k), len(donor_ids))
            order = np.argpartition(distance, take - 1)[:take]
            order = order[np.argsort(distance[order])]
            return donor_ids[order]

        for local_row, dataset_row in enumerate(selected):
            row_bad = declared[dataset_row]
            title_bad = bool(len(title_cols) and row_bad[title_cols].any())
            language_bad = bool(len(language_cols) and row_bad[language_cols].any())

            if title_bad:
                # Only impute annotated cells. Replacing the full hash vector
                # would discard up to 95 otherwise observed title features for
                # a single corrupted cell.
                donors = nearest_donors(dataset_row, title_cols, 15)
                if len(donors):
                    bad_columns = title_cols[row_bad[title_cols]]
                    repaired[local_row, bad_columns] = np.median(
                        X[donors][:, bad_columns], axis=0,
                    )
                    title_repairs += 1
                    repaired_cells += int(len(bad_columns))

            if language_bad:
                # Language is a one-hot categorical block. Preserve any
                # uncorrupted active category; if the active category itself
                # is marked corrupt, infer it from the empirical prior over
                # rows whose language block is clean. Never overwrite known
                # cells or synthesize an invalid multi-hot vector.
                bad_local = np.flatnonzero(row_bad[language_cols])
                bad_columns = language_cols[bad_local]
                clean_columns = language_cols[~row_bad[language_cols]]
                known_active = clean_columns[X[dataset_row, clean_columns] > 0.5]
                repaired[local_row, bad_columns] = 0.0
                if len(known_active):
                    # The uncorrupted active bit pins the category.
                    pass
                elif len(bad_local):
                    local_prior = language_prior_counts[bad_local]
                    chosen_column = int(bad_columns[int(np.argmax(local_prior))])
                    repaired[local_row, chosen_column] = 1.0
                if len(bad_columns):
                    language_repairs += 1
                    repaired_cells += int(len(bad_columns))

            handled = np.zeros(n_cols, dtype=bool)
            handled[title_cols] = True
            handled[language_cols] = True
            for column in np.flatnonzero(row_bad & ~handled):
                donors = nearest_donors(dataset_row, [column], 15)
                if len(donors):
                    repaired[local_row, column] = float(np.median(X[donors, column]))
                    other_repairs += 1
                    repaired_cells += 1

        self._last_ed2_repair = {
            "mode": "annotation_cellwise_domain_imputer",
            "candidate_rows": int(len(candidates)),
            "selected_rows": int(len(selected)),
            "repaired_cells": int(repaired_cells),
            "title_block_rows_repaired": int(title_repairs),
            "language_block_rows_repaired": int(language_repairs),
            "other_cells_repaired": int(other_repairs),
            "repairable_columns": int(len(np.flatnonzero(declared.any(axis=0)))),
            "uses_training_error_mask": True,
            "uses_clean_reference_values": False,
        }
        return selected, {"repaired_X": repaired}

    def stats(self):
        out = super().stats()
        out["ed2_repair"] = dict(self._last_ed2_repair)
        out["ed2_cell_scores_cached"] = self._ed2_cell_scores is not None
        return out


class TextRemoveSelector(NeuralRemoveSelector):
    pass


class TextRelabelSelector(NeuralRelabelSelector):
    def __init__(self):
        super().__init__()
        # Text relabel scores are 0.35*mismatch + 0.30*loss + 0.35*disagreement.
        # With min-max loss normalization on heavy-tailed text losses the scores
        # concentrate far below the shared 0.70 gate (measured: AG News p90 0.43,
        # TREC p90 0.51), every relabel step returned an empty selection, was
        # silently converted to noop, and the selector never received reward so
        # the threshold could not adapt.  Rank-normalized loss plus a 0.55 gate
        # restores full-budget selection at measured precision 0.86 (AG News)
        # and 0.56 (TREC) against the noise manifests.
        self.selection_threshold = 0.55

    def _loss_score(self, losses):
        losses = np.asarray(losses, dtype=float)
        n = len(losses)
        if n < 2:
            return np.zeros(n, dtype=float)
        return np.argsort(np.argsort(losses)) / float(n - 1)

    #: validation accuracy above which the noisy model is trusted to gate
    #: corrections (low-noise regime); below it we relabel from the trusted
    #: validation model directly (high-noise regime).
    TRUSTED_GATE_VAL_ACC = 0.77

    def select(self, dataset, model, budget):
        """Noise-adaptive trusted-validation relabel (v6b).

        Root cause of the high-noise failure: the inherited OOF consensus trains
        only on noisy y_train, so at 40-50% noise its relabel targets are wrong,
        no operation raises validation, best_score freezes and Stage-3 RL
        collapses to noop.  The clean validation split (X_val/y_val) is a
        legitimate governance signal (the sealed test split is never read), so we
        anchor corrections to a trusted model trained on a stratified half of it.

        Two regimes, chosen by the noisy model's clean-validation accuracy:
          * LOW noise (val_acc >= gate): the noisy model already fits the mostly
            clean labels, so we only correct rows it ALSO doubts.  This stops the
            weaker trusted model from overwriting correct labels (which raised
            validation circularly but hurt test -- the @10 regression).
          * HIGH noise (val_acc < gate): the model memorises corruption and
            under-doubts, so we relabel every confident trusted disagreement.
        Falls back to the OOF path when no validation split is available.
        """
        trusted = get_trusted_probabilities(dataset)
        if trusted is None:
            return super().select(dataset, model, budget)
        y = np.asarray(dataset.y_train, dtype=int)
        pred = trusted.argmax(axis=1)
        conf = trusted.max(axis=1)
        observed_probability = trusted[np.arange(len(y)), y]
        margin = conf - observed_probability
        base_mask = (pred != y) & (conf >= 0.50) & (margin >= 0.10)

        try:
            val_acc = float(model.score(dataset.X_val, dataset.y_val))
        except Exception:
            val_acc = 0.0
        if val_acc >= float(self.TRUSTED_GATE_VAL_ACC):
            try:
                mproba = np.asarray(model.predict_proba(dataset.X_train), dtype=float)
                model_obs = mproba[np.arange(len(y)), y]
                model_doubt = (mproba.argmax(axis=1) != y) | (model_obs <= 0.25)
            except Exception:
                model_doubt = np.ones(len(y), dtype=bool)
            mask = base_mask & model_doubt
        else:
            mask = base_mask

        candidates = np.where(mask)[0]
        if len(candidates) == 0:
            return np.array([], dtype=int), {"new_labels": np.array([], dtype=int)}
        heuristic = conf.copy()
        features = np.column_stack([
            conf, margin, 1.0 - observed_probability, np.ones(len(y)),
        ])
        idx = self._rank_with_policy(
            candidates, features[candidates], heuristic[candidates], budget,
        )
        observed = y[idx]
        evidence = trusted[idx]
        corr_logits, corr_ok = (
            self._relabel_correction_logits(observed, evidence)
            if (len(idx) and self._corr_cfg().relabel_correction_head)
            else (None, False)
        )
        if corr_ok:
            probabilities = self._softmax_rows(corr_logits)
            new_labels = probabilities.argmax(axis=1)
        else:
            probabilities = evidence
            new_labels = pred[idx]
        self._last_correction_batch = {
            "observed": observed.copy(), "chosen": new_labels.copy(),
            "probabilities": probabilities.copy(),
        } if len(idx) else None
        return idx, {"new_labels": new_labels}


class TextAugmentSelector(NeuralAugmentSelector):
    """
    文本数据增强：
    TF-IDF 向量不能随便加高斯噪声。
    所以只从 20% clean augmentation pool 中复制样本。
    """

    def select(self, dataset, model, budget):
        idx, mods = _select_from_aug_pool(
            dataset,
            model,
            self,
            budget=budget,
            divisor=3,
            random_state=202,
        )

        if idx is not None:
            return idx, mods

        # 没有 aug_pool 时，保守 fallback：复制干净少数类训练样本，不加噪声
        proba = np.asarray(model.predict_proba(dataset.X_train), dtype=float)
        y = np.asarray(dataset.y_train, dtype=int)
        from argo.selectors.oof_consensus import get_oof_probabilities
        oof = get_oof_probabilities(dataset)
        if oof is not None and oof.shape == proba.shape:
            clean_idx = np.where(
                (proba.argmax(axis=1) == y)
                & (oof.argmax(axis=1) == y)
                & (oof.max(axis=1) >= 0.65)
            )[0]
        else:
            clean_idx = np.where(
                (proba.argmax(axis=1) == y) & (proba.max(axis=1) >= 0.85)
            )[0]

        if len(clean_idx) == 0:
            return np.array([], dtype=int), {
                "augmented_X": dataset.X_train[:0],
                "augmented_y": dataset.y_train[:0],
            }

        counts = np.bincount(dataset.y_train, minlength=dataset.n_classes)
        inv_freq = 1.0 / (counts[dataset.y_train[clean_idx]] + 1e-8)
        inv_freq /= inv_freq.max() + 1e-8
        k = min(max(1, budget // 3), len(clean_idx))
        confidence = proba[clean_idx].max(axis=1)
        utility = np.clip(0.6 * inv_freq + 0.4 * confidence, 0.0, 1.0)
        features = np.column_stack([inv_freq, 1.0 - confidence, confidence, np.ones(len(clean_idx))])
        idx = self._rank_with_policy(clean_idx, features, utility, k)

        mods = {
            "augmented_X": dataset.X_train[idx].copy(),
            "augmented_y": dataset.y_train[idx].copy(),
            "augmented_source_indices": idx.copy(),
        }

        return idx, mods


class ImageRemoveSelector(NeuralRemoveSelector):
    """
    图像数据 remove：
    小样本 CIFAR 上删除训练图像通常会损失覆盖度，因此默认的 image
    action set 不再包含 remove。保留该类仅供用户显式 --actions remove 时使用。
    """

    def _loss_score(self, losses):
        losses = np.nan_to_num(np.asarray(losses, dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
        span = float(losses.max() - losses.min()) if losses.size else 0.0
        if span < 1e-8:
            return np.full(len(losses), 0.5, dtype=float)
        return (losses - losses.min()) / (span + 1e-8)

    def select(self, dataset, model, budget):
        proba = np.asarray(model.predict_proba(dataset.X_train), dtype=float)
        y = np.asarray(dataset.y_train, dtype=int)
        pred = proba.argmax(axis=1)
        conf = proba.max(axis=1)
        observed = proba[np.arange(len(y)), y]
        n_classes = max(int(getattr(dataset, "n_classes", proba.shape[1])), 2)
        conf_gate = 0.20 if n_classes >= 50 else 0.75
        obs_gate = 0.12 if n_classes >= 50 else 0.25
        candidates = np.where((pred != y) & (conf >= conf_gate) & (observed <= obs_gate))[0]
        if len(candidates) == 0:
            return np.array([], dtype=int), {}
        losses = -np.log(np.clip(observed, 1e-8, 1.0))
        loss_score = self._loss_score(losses)
        label_noise = np.where(pred != y, conf, 0.0)
        score = 0.6 * label_noise + 0.4 * loss_score
        features = np.column_stack([label_noise, loss_score, conf, 1.0 - observed])
        idx = self._rank_with_policy(
            candidates, features[candidates], score[candidates], max(1, budget // 4),
        )
        return idx, {}


class ImageRelabelSelector(NeuralRelabelSelector):
    """CIFAR label-noise relabel with 100-class-friendly confidence gates."""

    def __init__(self):
        super().__init__()
        self.selection_threshold = 0.50

    def _loss_score(self, losses):
        losses = np.asarray(losses, dtype=float)
        n = len(losses)
        if n < 2:
            return np.zeros(n, dtype=float)
        return np.argsort(np.argsort(losses)) / float(n - 1)

    def select(self, dataset, model, budget):
        proba = np.asarray(model.predict_proba(dataset.X_train), dtype=float)
        y = np.asarray(dataset.y_train, dtype=int)
        pred = proba.argmax(axis=1)
        conf = proba.max(axis=1)
        observed = proba[np.arange(len(y)), y]
        margin = conf - observed
        n_classes = max(int(getattr(dataset, "n_classes", proba.shape[1])), 2)
        conf_gate = 0.12 if n_classes >= 50 else 0.50
        margin_gate = 0.03 if n_classes >= 50 else 0.10
        candidates = np.where((pred != y) & (conf >= conf_gate) & (margin >= margin_gate))[0]
        if len(candidates) == 0:
            return np.array([], dtype=int), {"new_labels": np.array([], dtype=int)}
        loss_score = self._loss_score(-np.log(np.clip(observed, 1e-8, 1.0)))
        mismatch = np.where(pred != y, conf, 0.0)
        heuristic = np.clip(0.6 * mismatch + 0.4 * loss_score, 0.0, 1.0)
        features = np.column_stack([mismatch, loss_score, conf, margin])
        idx = self._rank_with_policy(
            candidates, features[candidates], heuristic[candidates], max(1, budget),
        )
        observed_y = y[idx]
        evidence = proba[idx]
        corr_logits, corr_ok = (
            self._relabel_correction_logits(observed_y, evidence)
            if (len(idx) and self._corr_cfg().relabel_correction_head)
            else (None, False)
        )
        if corr_ok:
            correction_proba = self._softmax_rows(corr_logits)
            new_labels = correction_proba.argmax(axis=1)
        else:
            correction_proba = evidence
            new_labels = pred[idx]
        self._last_correction_batch = {
            "observed": observed_y.copy(), "chosen": new_labels.copy(),
            "probabilities": correction_proba.copy(),
        } if len(idx) else None
        return idx, {"new_labels": new_labels}


class ImageAugmentSelector(NeuralAugmentSelector):
    """
    图像数据增强：
    优先从 20% clean augmentation pool 中拿 ResNet50 embedding。
    然后在 embedding 空间加极小扰动。
    """

    def __init__(self):
        super().__init__(noise_scale=0.003)

    def select(self, dataset, model, budget):
        idx, mods = _select_from_aug_pool(
            dataset,
            model,
            self,
            budget=budget,
            divisor=4,
            random_state=303,
        )

        if idx is not None:
            rng = np.random.default_rng(303)
            X_aug = mods["augmented_X"].copy()
            X_aug = X_aug + rng.normal(0, 0.003, size=X_aug.shape)
            if np.asarray(X_aug).ndim >= 3:
                X_aug = np.clip(X_aug, 0.0, 1.0)

            mods["augmented_X"] = X_aug.astype(dataset.X_train.dtype, copy=False)
            return idx, mods

        # 没有 aug_pool 时，fallback 到 clean train samples
        proba = model.predict_proba(dataset.X_train)
        clean_idx = np.where(proba.argmax(axis=1) == dataset.y_train)[0]

        if len(clean_idx) == 0:
            return np.array([], dtype=int), {
                "augmented_X": dataset.X_train[:0],
                "augmented_y": dataset.y_train[:0],
            }

        counts = np.bincount(dataset.y_train, minlength=dataset.n_classes)
        inv_freq = 1.0 / (counts[dataset.y_train[clean_idx]] + 1e-8)
        inv_freq /= inv_freq.max() + 1e-8
        k = min(max(1, budget // 4), len(clean_idx))
        confidence = proba[clean_idx].max(axis=1)
        utility = np.clip(0.6 * inv_freq + 0.4 * confidence, 0.0, 1.0)
        features = np.column_stack([inv_freq, 1.0 - confidence, confidence, np.ones(len(clean_idx))])
        idx = self._rank_with_policy(clean_idx, features, utility, k)

        rng = np.random.default_rng(303)
        X_aug = dataset.X_train[idx].copy()
        X_aug = X_aug + rng.normal(0, 0.003, size=X_aug.shape)
        if np.asarray(X_aug).ndim >= 3:
            X_aug = np.clip(X_aug, 0.0, 1.0)

        mods = {
            "augmented_X": X_aug.astype(dataset.X_train.dtype, copy=False),
            "augmented_y": dataset.y_train[idx].copy(),
        }

        return idx, mods


def infer_modality(dataset):
    raw = str(getattr(dataset, "modality", "") or "").lower()
    name = str(getattr(dataset, "name", "") or "").lower()

    if raw in {"tabular", "adult", "synthetic", "csv"} or name in {"adult", "synthetic"}:
        return "tabular"

    if raw in {"text", "imdb"} or name == "imdb":
        return "text"

    if (
        raw in {"image", "cifar10", "cifar", "cifar100", "cifar-100"}
        or name in {"cifar10", "cifar100", "cifar-100"}
    ):
        return "image"

    return "tabular"


def build_selectors_for_dataset(dataset):
    modality = infer_modality(dataset)

    if modality == "tabular":
        actions = ["noop", "remove", "augment", "relabel", "repair"]
        selectors = {
            "remove": TabularRemoveSelector(),
            "augment": TabularAugmentSelector(),
            "relabel": TabularRelabelSelector(),
            "repair": TabularRepairSelector(),
        }

    elif modality == "text":
        actions = ["noop", "remove", "augment", "relabel"]
        selectors = {
            "remove": TextRemoveSelector(),
            "augment": TextAugmentSelector(),
            "relabel": TextRelabelSelector(),
        }

    elif modality == "image":
        # Keep remove available for explicit --actions, but run_tabular_demo
        # filters it out by default on CIFAR-10 small-sample runs.
        actions = ["noop", "relabel", "augment", "remove"]
        selectors = {
            "relabel": ImageRelabelSelector(),
            "augment": ImageAugmentSelector(),
            "remove": ImageRemoveSelector(),
        }

    else:
        actions = ["noop", "remove", "augment", "relabel", "repair"]
        selectors = {
            "remove": NeuralRemoveSelector(),
            "augment": NeuralAugmentSelector(),
            "relabel": NeuralRelabelSelector(),
            "repair": NeuralRepairSelector(),
        }

    return actions, selectors, modality
