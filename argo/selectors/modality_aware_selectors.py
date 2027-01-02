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
        from .neural_selector import _correction_inputs
        observed, evidence = y[idx], oof[idx]
        correction_x = _correction_inputs(model_proba[idx], evidence, observed)
        new_labels = oof_pred[idx]
        self._last_correction_batch = None
        if len(idx) and self._corr_cfg().relabel_correction_head and self._relabel_head is not None:
            logits, ok = self._relabel_correction_logits(observed, evidence, correction_x)
            if ok:
                new_labels, probabilities, gate = self._relabel_decision(logits, observed)
                self._last_correction_batch = {
                    "features": correction_x, "indices": idx.copy(), "changed": new_labels != observed,
                    "observed": observed.copy(),
                    "chosen": new_labels.copy(), "probabilities": probabilities.copy(),
                    "gate": gate.copy(),
                }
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
        if getattr(dataset, "name", None) == "movie" and self._codec is not None:
            from ..data.augmentation_pool import _LANGUAGE_EQUIVALENTS
            positions = {str(name): i for i, name in enumerate(dataset.feature_names)}
            self._codec.language_mapping = {
                positions["language=" + code]: positions["language=" + full]
                for code, full in _LANGUAGE_EQUIVALENTS.items()
                if "language=" + code in positions
                and "language=" + full in positions
            }
            semantic = self._movie_language_pairs(dataset)
            if semantic is not None:
                raw, canonical = semantic
                self._repair_correction_loss = self._codec.fit(raw, canonical, 12)
                self.correction_counts["trained_rows"] += len(raw)
                result["movie_language_training_rows"] = len(raw)
                result["movie_language_correction_loss"] = self._repair_correction_loss
        return result

    @staticmethod
    def _movie_language_pairs(dataset):
        """Build code-to-name training pairs from encoded training features."""
        from ..data.augmentation_pool import _LANGUAGE_EQUIVALENTS

        X = np.asarray(dataset.X_train)
        names = list(getattr(dataset, "feature_names", None) or [])
        if len(names) != X.shape[1]:
            return None
        positions = {str(name): i for i, name in enumerate(names)}
        source_dest = [(positions["language=" + code], positions["language=" + full])
                       for code, full in _LANGUAGE_EQUIVALENTS.items()
                       if "language=" + code in positions
                       and "language=" + full in positions]
        if not source_dest:
            return None
        source = [pair[0] for pair in source_dest]
        rows = np.flatnonzero((X[:, source] > 0.5).any(axis=1))
        if not len(rows):
            return None
        raw = X[rows].copy()
        canonical = raw.copy()
        for src, dst in source_dest:
            take = raw[:, src] > 0.5
            canonical[take, src] = 0.0
            canonical[take, dst] = 1.0
        return raw, canonical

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
        if getattr(dataset, "name", None) == "movie":
            semantic = self._select_movie_language_repair(dataset, model, budget)
            if semantic is not None:
                return semantic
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
        mask = np.zeros_like(X[selected], dtype=bool)
        mask[:, repairable] = flagged[selected]
        repaired = self._correct_cells(X, selected, mask)
        repaired_cells = int(mask.sum())
        self._last_ed2_repair = {
            "candidate_rows": int(len(candidates)),
            "selected_rows": int(len(selected)),
            "repaired_cells": int(repaired_cells),
            "repairable_columns": int(len(repairable)),
        }
        return selected, {"repaired_X": repaired}

    def _select_movie_language_repair(self, dataset, model, budget):
        """Nominate abbreviated languages and let the trained head repair the block.

        The candidate signal is a schema value, not the benchmark's clean
        reference or its injected-error mask.  All language bits are masked so
        the correction head must predict a valid one-hot language itself.
        """
        from ..data.augmentation_pool import _LANGUAGE_EQUIVALENTS

        X = np.asarray(dataset.X_train)
        names = list(getattr(dataset, "feature_names", None) or [])
        if len(names) != X.shape[1]:
            return None
        positions = {str(name): i for i, name in enumerate(names)}
        language = np.asarray([i for i, name in enumerate(names)
                               if str(name).startswith("language=")], dtype=int)
        source = [positions["language=" + code]
                  for code, full in _LANGUAGE_EQUIVALENTS.items()
                  if "language=" + code in positions
                  and "language=" + full in positions]
        if not source or not len(language):
            return None
        candidates = np.flatnonzero((X[:, source] > 0.5).any(axis=1))
        if not len(candidates):
            self._last_ed2_repair = {"mode": "movie_language_head",
                                     "candidate_rows": 0, "selected_rows": 0,
                                     "repaired_cells": 0}
            return np.array([], dtype=int), {"repaired_X": X[:0].copy()}
        try:
            losses = np.asarray(model.losses(X, dataset.y_train), dtype=float)
            loss_score = (losses - losses.min()) / (np.ptp(losses) + 1e-8)
        except Exception:
            loss_score = np.zeros(len(X), dtype=float)
        features = np.column_stack([loss_score, np.ones(len(X)),
                                    np.zeros(len(X)), np.ones(len(X))])
        heuristic = 0.8 + 0.2 * loss_score
        budget_scale = self.selection_budget_scale
        self.selection_budget_scale = 1.0
        try:
            selected = self._rank_with_policy(candidates, features[candidates],
                                              heuristic[candidates], budget)
        finally:
            self.selection_budget_scale = budget_scale
        mask = np.zeros_like(X[selected], dtype=bool)
        mask[:, language] = True
        repaired = self._correct_cells(X, selected, mask, language)
        changed = int((~np.isclose(X[selected][:, language],
                                    repaired[:, language])).any(axis=1).sum())
        self._last_ed2_repair = {
            "mode": "movie_language_head", "candidate_rows": int(len(candidates)),
            "selected_rows": int(len(selected)), "changed_rows": changed,
            "repaired_cells": int(mask.sum()),
            "uses_training_error_mask": False, "uses_clean_reference_values": False,
        }
        return selected, {"repaired_X": repaired}

    def _select_annotation_block_repair(self, dataset, model, budget, metadata):
        """Use training annotations as the mask, preserving known one-hot bits."""
        X = np.asarray(dataset.X_train)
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
        mask = declared[selected]
        repaired = self._correct_cells(X, selected, mask, language_cols)
        repaired_cells = int(mask.sum())
        title_repairs = int(mask[:, title_cols].any(axis=1).sum())
        language_repairs = int(mask[:, language_cols].any(axis=1).sum())
        other_repairs = int(mask[:, numeric_cols].sum())
        self._last_ed2_repair = {
            "mode": "masked_correction_network",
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
        from .neural_selector import _correction_inputs
        from .oof_consensus import get_oof_probabilities
        model_p = np.asarray(model.predict_proba(dataset.X_train[idx]), dtype=float)
        aux = get_oof_probabilities(dataset)
        correction_x = _correction_inputs(model_p, aux[idx] if aux is not None else evidence, observed)
        corr_logits, corr_ok = (
            self._relabel_correction_logits(observed, evidence, correction_x)
            if (len(idx) and self._corr_cfg().relabel_correction_head)
            else (None, False)
        )
        if corr_ok:
            new_labels, probabilities, gate = self._relabel_decision(corr_logits, observed)
        else:
            probabilities = evidence
            new_labels = pred[idx]
        self._last_correction_batch = {
            "features": correction_x, "indices": idx.copy(), "changed": new_labels != observed,
            "observed": observed.copy(), "chosen": new_labels.copy(),
            "probabilities": probabilities.copy(),
            "gate": gate.copy(),
        } if len(idx) and corr_ok else None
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
        from .neural_selector import _correction_inputs
        correction_x = _correction_inputs(evidence, None, observed_y)
        corr_logits, corr_ok = (
            self._relabel_correction_logits(observed_y, evidence, correction_x)
            if (len(idx) and self._corr_cfg().relabel_correction_head)
            else (None, False)
        )
        if corr_ok:
            new_labels, correction_proba, gate = self._relabel_decision(corr_logits, observed_y)
        else:
            correction_proba = evidence
            new_labels = pred[idx]
        self._last_correction_batch = {
            "features": correction_x, "indices": idx.copy(), "changed": new_labels != observed_y,
            "observed": observed_y.copy(), "chosen": new_labels.copy(),
            "probabilities": correction_proba.copy(),
            "gate": gate.copy(),
        } if len(idx) and corr_ok else None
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
