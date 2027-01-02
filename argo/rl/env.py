from dataclasses import dataclass
import copy
import os
import time
import numpy as np
from argo.governance.operations import apply_operation
from argo.governance.reward import compute_reward
from argo.data.diagnostics import compute_diagnostics


@dataclass
class StepResult:
    state: object
    next_state: object
    action_id: int
    action_name: str
    reward: float
    old_score: float
    new_score: float
    n_processed: int
    indices: object
    modifications: dict
    user_score: float = 0.0
    selector_updated: bool = False
    reverted: bool = False
    feedback: object = None
    used_proxy: bool = False
    diff_score: float = None
    diff_prefiltered: bool = False
    issues_resolved_ratio: float = 0.0
    operational_cost: float = 0.0
    exact_evaluation: bool = True
    decision_summary: object = None
    noise_count_before: int = None
    noise_count_after: int = None
    noise_reduction_ratio: float = 0.0
    full_retrain_checkpoint: bool = False
    full_retrain_seconds: float = 0.0
    full_retrain_triggers: tuple = ()


class ARGOEnv:
    def __init__(
        self,
        dataset,
        model,
        state_encoder,
        selectors,
        budget_ratio=0.025,
        rollback_on_negative=True,
        proxy_reward_trainer=None,
        rollback_tolerance=0.003,
        use_differential_training=False,
        clean_indices=None,
        diff_clean_epochs=5,
        diff_dirty_epochs=1,
        diff_dirty_scope="active",
        diff_alpha=1e-4,
        diff_mode="shadow",
        diff_confirm_margin=0.02,
        diff_skip_user_threshold=0.0,
        image_ft_epochs=3,
        image_ft_lr_factor=0.05,
        exact_eval_interval=10,
        full_retrain_modified_ratio=0.20,
        transactional_commits=False,
        commit_min_gain=0.0,
        verbose=False,
        lambda_noise_reduction=0.0,
        fit_initial_model=True,
    ):
        self.dataset = dataset
        self.model = model
        self.state_encoder = state_encoder
        self.selectors = selectors
        self.budget_ratio = budget_ratio
        self.rollback_on_negative = rollback_on_negative
        self.proxy_reward_trainer = proxy_reward_trainer
        self.rollback_tolerance = rollback_tolerance
        self.verbose = bool(verbose)
        self.lambda_noise_reduction = max(0.0, float(lambda_noise_reduction))
        self._noise_reward_uses_manifest = bool(
            self.lambda_noise_reduction > 0.0
            and getattr(self.dataset, "noise_remaining_train", None) is not None
            and getattr(self.dataset, "sample_ids_train", None) is not None
        )
        self._cellwise_feature_noise_reward = bool(
            self._noise_reward_uses_manifest
            and os.environ.get("ARGO_MOVIE_CELLWISE_FEATURE_REWARD", "0") == "1"
            and bool((getattr(self.dataset, "metadata", None) or {}).get(
                "feature_only_noise", False,
            ))
            and getattr(self.dataset, "noise_feature_mask_train", None) is not None
            and getattr(self.dataset, "noise_reference_X_train", None) is not None
        )
        self._noise_reward_source = (
            "movie_cleanml_feature_cells"
            if self._cellwise_feature_noise_reward
            else
            "injected_manifest_ids"
            if self._noise_reward_uses_manifest
            else "model_loss_threshold"
            if self.lambda_noise_reduction > 0.0
            else "disabled"
        )
        self._current_noise_count = None

        self._use_diff = bool(use_differential_training)
        self._diff_model = None
        self._diff_deferred = False
        self._dirty_indices = np.array([], dtype=int)
        self._diff_clean_epochs = int(diff_clean_epochs)
        self._diff_dirty_epochs = int(diff_dirty_epochs)
        self._diff_dirty_scope = str(diff_dirty_scope or "active").lower()
        self._diff_alpha = float(diff_alpha)
        self._diff_mode = str(diff_mode or "shadow").lower()
        self._diff_confirm_margin = float(diff_confirm_margin)
        self._diff_skip_user_threshold = float(diff_skip_user_threshold)
        self._img_ft_epochs = int(image_ft_epochs)
        self._img_ft_lr_factor = float(image_ft_lr_factor)
        self.exact_eval_interval = max(1, int(exact_eval_interval))
        self.full_retrain_modified_ratio = float(full_retrain_modified_ratio)
        self.transactional_commits = bool(transactional_commits)
        self.commit_min_gain = float(commit_min_gain)
        self._steps_since_exact = 0
        self._modified_since_full = 0
        self._validation_score_override = None
        self._state_revision = 0
        self._noop_streak = 0

        if fit_initial_model:
            self.model.fit(self.dataset.X_train, self.dataset.y_train)
        initial_diag = compute_diagnostics(self.dataset.X_train, self.dataset.y_train, self.model)
        if self._noise_reward_uses_manifest:
            if self._cellwise_feature_noise_reward:
                self._current_noise_count = self._feature_error_count(self.dataset)
            else:
                self._current_noise_count = int(
                    np.count_nonzero(self.dataset.noise_remaining_train)
                )
            self._initial_estimated_noise_count = self._current_noise_count
        else:
            self._initial_estimated_noise_count = (
                self._estimated_noise_count(self.dataset, self.model)
                if self.lambda_noise_reduction > 0.0 else 0
            )
        self._initial_issue_mass = {
            "remove": float(np.maximum(initial_diag.label_noise_scores, initial_diag.outlier_scores).sum()),
            "relabel": float(initial_diag.label_noise_scores.sum()),
            "repair": float(initial_diag.outlier_scores.sum()),
            "augment": float(max(initial_diag.imbalance_score, 1e-6) * len(self.dataset.y_train)),
        }
        if self._use_diff and clean_indices is not None:
            self.enable_differential(clean_indices)

    def get_state(self):
        return self.state_encoder.encode(
            self.dataset, self.model,
            validation_score_override=self._validation_score_override,
            cache_token=self._state_revision,
        )

    @staticmethod
    def _estimated_noise_count(dataset, model):
        """Count training rows with loss above uniform-class cross entropy."""
        y = np.asarray(dataset.y_train, dtype=int)
        if len(y) == 0:
            return 0
        try:
            losses = np.asarray(model.losses(dataset.X_train, y), dtype=float).reshape(-1)
        except Exception:
            proba = np.asarray(model.predict_proba(dataset.X_train), dtype=float)
            losses = -np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1.0))
        if len(losses) != len(y):
            raise ValueError("per-sample loss count does not match the training rows")
        losses = np.nan_to_num(losses, nan=np.inf, posinf=np.inf, neginf=-np.inf)
        threshold = float(np.log(max(2, int(getattr(dataset, "n_classes", 2)))) )
        return int(np.count_nonzero(losses > threshold))

    @staticmethod
    def _feature_error_count(dataset, indices=None):
        mask = np.asarray(dataset.noise_feature_mask_train, dtype=bool)
        current = dataset.X_train
        reference = dataset.noise_reference_X_train
        if indices is not None:
            indices = np.asarray(indices, dtype=int)
            mask = mask[indices]
            current = current[indices]
            reference = reference[indices]
        try:
            from scipy.sparse import issparse
            if issparse(current):
                current = current.toarray()
            if issparse(reference):
                reference = reference.toarray()
        except Exception:
            pass
        current = np.asarray(current)
        reference = np.asarray(reference)
        return int(np.count_nonzero(mask & (np.abs(current - reference) > 1e-6)))

    def _manifest_noise_count_after(self, dataset_before, dataset_after, action_name, indices, count_before):
        """Update injected-noise count only for rows touched by this action."""
        indices = np.asarray(indices, dtype=int)
        before_mask = np.asarray(dataset_before.noise_remaining_train, dtype=bool)
        # `apply_action` already returns an independent Dataset copy.  Mutate
        # only this step's selected rows instead of copying the full mask again.
        after_mask = np.asarray(dataset_after.noise_remaining_train, dtype=bool)
        if action_name == "remove":
            if self._cellwise_feature_noise_reward:
                removed_cells = self._feature_error_count(dataset_before, indices)
                return max(0, int(count_before) - removed_cells)
            removed = int(np.count_nonzero(before_mask[indices]))
            return max(0, int(count_before) - removed)

        if len(indices) == 0:
            return int(count_before)

        types = np.asarray(dataset_before.noise_types_train, dtype=object)[indices]
        if action_name == "relabel":
            local = np.flatnonzero(types == "asymmetric_label")
            if len(local):
                affected = indices[local]
                clean = getattr(dataset_after, "noise_target_y_train", None)
                if clean is None:
                    raise ValueError("manifest relabel reward requires manifest label targets")
                after_mask[affected] = (
                    np.asarray(dataset_after.y_train)[affected]
                    != np.asarray(clean)[affected]
                )
                dataset_after.noise_remaining_train = after_mask
                return int(count_before) + int(
                    np.count_nonzero(after_mask[affected])
                    - np.count_nonzero(before_mask[affected])
                )

        if action_name == "repair":
            local = np.flatnonzero(
                (types != "") & (types != "asymmetric_label")
            )
            if len(local):
                affected = indices[local]
                feature_mask = np.asarray(
                    dataset_before.noise_feature_mask_train, dtype=bool,
                )[affected]
                current = dataset_after.X_train[affected]
                reference = dataset_after.noise_reference_X_train[affected]
                try:
                    from scipy.sparse import issparse
                    if issparse(current):
                        current = current.toarray()
                    if issparse(reference):
                        reference = reference.toarray()
                except Exception:
                    pass
                remaining = np.any(
                    feature_mask
                    & (np.abs(np.asarray(current) - np.asarray(reference)) > 1e-6),
                    axis=1,
                )
                after_mask[affected] = remaining
                dataset_after.noise_remaining_train = after_mask
                if self._cellwise_feature_noise_reward:
                    before_cells = self._feature_error_count(dataset_before, affected)
                    after_cells = self._feature_error_count(dataset_after, affected)
                    return max(
                        0, int(count_before) - before_cells + after_cells,
                    )
                return int(count_before) + int(
                    np.count_nonzero(after_mask[affected])
                    - np.count_nonzero(before_mask[affected])
                )

        # Augment and noop do not resolve an existing injected-noise record.
        return int(count_before)

    def _action_onehot(self, action_id):
        onehot = np.zeros(self.state_encoder.action_dim, dtype="float32")
        if action_id < len(onehot):
            onehot[action_id] = 1.0
        return onehot

    @staticmethod
    def _filter_array_like(value, keep):
        try:
            return np.asarray(value)[keep]
        except Exception:
            return value

    def _protected_clean_mask(self):
        mask = getattr(self.dataset, "protected_clean_mask", None)
        if mask is None:
            return None
        mask = np.asarray(mask, dtype=bool)
        if len(mask) != len(self.dataset.y_train):
            return None
        return mask

    def _filter_protected_clean_indices(self, action_name, indices, modifications):
        if action_name in {"noop", "augment"} or len(indices) == 0:
            return indices, modifications
        mask = self._protected_clean_mask()
        if mask is None:
            return indices, modifications

        indices = np.asarray(indices, dtype=int)
        valid = (indices >= 0) & (indices < len(mask))
        safe_indices = indices.clip(0, max(0, len(mask) - 1))
        allowed = valid & (~mask[safe_indices])
        if allowed.all():
            return indices, modifications

        new_indices = indices[allowed]
        new_mods = dict(modifications)
        if action_name == "relabel" and "new_labels" in new_mods:
            new_mods["new_labels"] = self._filter_array_like(new_mods["new_labels"], allowed)
        elif action_name == "repair" and "repaired_X" in new_mods:
            new_mods["repaired_X"] = self._filter_array_like(new_mods["repaired_X"], allowed)
        elif action_name == "augment":
            for key in ["augmented_X", "augmented_y", "augmented_y_clean"]:
                if key in new_mods:
                    new_mods[key] = self._filter_array_like(new_mods[key], allowed)

        if self.verbose:
            dropped = int(len(indices) - len(new_indices))
            if dropped > 0:
                print(f"[ARGOEnv] protected clean filter dropped {dropped} {action_name} rows")
        return new_indices, new_mods

    @staticmethod
    def _dirty_indices_after_operation(action_name, old_n, new_n, indices):
        if action_name == "augment":
            return np.arange(old_n, new_n, dtype=int)
        if action_name == "remove":
            return np.array([], dtype=int)
        return np.asarray(indices, dtype=int)

    def _make_differential_model(self, dataset, clean_indices=None):
        from argo.models.downstream_model import DifferentialDownstreamModel
        exact_base = getattr(self.model, "_base", self.model)
        diff_model = DifferentialDownstreamModel(
            base_model=exact_base,
            clean_indices=clean_indices,
            use_differential=True,
            clean_epochs=self._diff_clean_epochs,
            dirty_epochs=self._diff_dirty_epochs,
            dirty_scope=self._diff_dirty_scope,
            alpha=self._diff_alpha,
            image_ft_epochs=self._img_ft_epochs,
            image_ft_lr_factor=self._img_ft_lr_factor,
            verbose=self.verbose,
        )
        diff_model.pretrain_clean(
            dataset.X_train,
            dataset.y_train,
            clean_mask=getattr(dataset, "protected_clean_mask", None),
        )
        return diff_model

    def _diff_fit(self, new_dataset, dirty_indices, action_name=None):
        """Fit the active downstream model.

        In legacy/replace mode, the differential model becomes self.model.
        In shadow mode this method should not be used for final scoring.
        """
        if not self._use_diff or self._diff_mode == "shadow":
            self.model.fit(new_dataset.X_train, new_dataset.y_train)
            return

        if self._diff_model is None:
            self._diff_model = self._make_differential_model(new_dataset)

        self._diff_model.fit(
            new_dataset.X_train,
            new_dataset.y_train,
            dirty_indices=dirty_indices,
            clean_mask=getattr(new_dataset, "protected_clean_mask", None),
            action_name=action_name,
        )
        self.model = self._diff_model

    def _diff_shadow_fit_score(self, new_dataset, dirty_indices, action_name=None):
        """Update the shadow differential model and return its validation score.

        The real downstream model is left untouched.  The shadow model is built
        lazily so a run does not pay the clean-pretrain cost unless an action
        can actually be filtered by the differential evaluator.  Caller is
        responsible for restoring self._diff_model when the candidate operation
        is rejected.
        """
        if not self._use_diff:
            return None
        if self._diff_model is None:
            self._diff_model = self._make_differential_model(new_dataset)
            self._diff_deferred = False
        self._diff_model.fit(
            new_dataset.X_train,
            new_dataset.y_train,
            dirty_indices=dirty_indices,
            clean_mask=getattr(new_dataset, "protected_clean_mask", None),
            action_name=action_name,
        )
        return float(self._diff_model.score(new_dataset.X_val, new_dataset.y_val))

    def _diff_shadow_delta_gain(self, old_dataset, new_dataset, action_name, indices):
        """Compare a proposal before/after with the same local surrogate.

        Absolute RF and logistic validation scores are not comparable.  This
        method uses only the within-surrogate delta as a cheap conservative
        prefilter; a positive delta still requires a full downstream retrain
        before a transactional commit.
        """
        if self._diff_model is None:
            self._diff_model = self._make_differential_model(old_dataset)
            self._diff_deferred = False
        before = float(self._diff_model.score(old_dataset.X_val, old_dataset.y_val))
        added_x, added_y, removed_x, removed_y = self._delta_payload(
            old_dataset, new_dataset, action_name, indices,
        )
        self._diff_model.fit_delta(
            old_dataset.X_train,
            old_dataset.y_train,
            added_X=added_x,
            added_y=added_y,
            removed_X=removed_x,
            removed_y=removed_y,
            action_name=action_name,
        )
        after = float(self._diff_model.score(new_dataset.X_val, new_dataset.y_val))
        return before, after

    def _diff_shadow_should_confirm(self, action_name, old_score, diff_score, user_score):
        """Return True if the candidate should be checked by the real model.

        Shadow differential training is intentionally conservative: it may skip
        only actions that both the fast differential evaluator and the user/oracle
        signal consider weak.  Relabel/remove are always confirmed because, in
        Adult experiments, they are often beneficial under the downstream model even when
        an SGD dirty-replay approximation is pessimistic.
        """
        if diff_score is None:
            return True
        if action_name in {"relabel", "remove"}:
            return True
        if user_score > self._diff_skip_user_threshold:
            return True
        return diff_score >= old_score - self._diff_confirm_margin

    def enable_differential(self, clean_indices):
        if not self._use_diff:
            return

        clean_indices = np.asarray(clean_indices, dtype=int)
        n = len(self.dataset.y_train)
        clean_indices = clean_indices[(clean_indices >= 0) & (clean_indices < n)]
        # Stage-I high-confidence rows bootstrap the selectors.  The paper does
        # not freeze them against later governance, so do not install a
        # protected-clean mask here.  Differential training starts from the
        # complete current dataset as theta_t in Eq. (12).

        if self._diff_mode == "shadow":
            # In shadow mode the diff model is only a prefilter.  Build it lazily
            # on the first action that is not force-confirmed; otherwise Adult
            # runs with relabel/remove/positive-feedback augment pay clean
            # pretrain overhead without any chance to skip a real model fit.
            self._diff_model = None
            self._diff_deferred = True
        else:
            # Legacy/replace mode: differential replay replaces the downstream model.
            self._diff_model = self._make_differential_model(self.dataset, clean_indices=clean_indices)
            self.model = self._diff_model
            self._diff_deferred = False

        if self.verbose:
            status = "deferred" if self._diff_deferred else "active"
            print(
                f"[ARGOEnv] Differential training enabled after Stage-I identified "
                f"{len(clean_indices)} high-confidence rows | mode={self._diff_mode} "
                f"| status={status}"
            )

    @staticmethod
    def _delta_payload(old_dataset, new_dataset, action_name, indices):
        """Return Delta D+ and Delta D- for Eq. (12)."""
        from scipy.sparse import issparse
        indices = np.asarray(indices, dtype=int)
        old_x = old_dataset.X_train
        if not issparse(old_x):
            old_x = np.asarray(old_x)
        new_x = new_dataset.X_train
        if not issparse(new_x):
            new_x = np.asarray(new_x)
        empty_x = old_x[:0]
        empty_y = np.asarray(old_dataset.y_train)[:0]
        added_x, added_y = empty_x, empty_y
        removed_x, removed_y = empty_x, empty_y
        if action_name == "remove" and len(indices):
            removed_x = old_x[indices]
            removed_y = np.asarray(old_dataset.y_train)[indices]
        elif action_name == "augment":
            n_added = max(0, len(new_dataset.y_train) - len(old_dataset.y_train))
            if n_added:
                added_x = new_x[-n_added:]
                added_y = np.asarray(new_dataset.y_train)[-n_added:]
        elif action_name in {"relabel", "repair"} and len(indices):
            removed_x = old_x[indices]
            removed_y = np.asarray(old_dataset.y_train)[indices]
            added_x = new_x[indices]
            added_y = np.asarray(new_dataset.y_train)[indices]
        return added_x, added_y, removed_x, removed_y

    def _diff_delta_fit(self, old_dataset, new_dataset, action_name, indices):
        if self._diff_model is None:
            self._diff_model = self._make_differential_model(old_dataset)
            self._diff_deferred = False
        added_x, added_y, removed_x, removed_y = self._delta_payload(
            old_dataset, new_dataset, action_name, indices
        )
        self._diff_model.fit_delta(
            old_dataset.X_train,
            old_dataset.y_train,
            added_X=added_x,
            added_y=added_y,
            removed_X=removed_x,
            removed_y=removed_y,
            action_name=action_name,
        )
        self.model = self._diff_model

    @staticmethod
    def _val_score_from_state(state, fallback_fn):
        try:
            # StateEncoder global layout: train performance at 4, validation at 5.
            return float(state[5])
        except Exception:
            return float(fallback_fn())

    def _legacy_step(self, action_id, action_name, feedback_provider=None, user_feedback=None, precomputed_state=None):
        # Keep the compatibility entrypoint, but route it through the current
        # Eq. (10) implementation.  The historical body below decided whether
        # to use the proxy before rho(Delta D) existed and could return a reward
        # without applying the operation; it must never be executed.
        return self.step(
            action_id, action_name,
            feedback_provider=feedback_provider,
            user_feedback=user_feedback,
            precomputed_state=precomputed_state,
        )

        # Unreachable historical implementation retained temporarily for old
        # line-level audit references.
        state = precomputed_state if precomputed_state is not None else self.get_state()
        action_onehot = self._action_onehot(action_id)
        proxy_trainer = self.proxy_reward_trainer

        # Fast proxy path: the current proxy semantics are an abstract reward
        # estimate for (state, action) and do not apply the cleaning operation.
        # Therefore we can decide before selector/oracle/model-copy work.
        # This makes proxy coverage translate into wall-clock savings.
        if (
            proxy_trainer is not None
            and proxy_trainer.is_active
            and action_name != "noop"
            and proxy_trainer.should_use_proxy(state, action_onehot)
        ):
            old_score = self._val_score_from_state(
                state, lambda: self.model.score(self.dataset.X_val, self.dataset.y_val)
            )
            reward = proxy_trainer.predict_proxy_reward(state, action_onehot)
            proxy_trainer.on_step_completed(
                state=state,
                action_id=action_id,
                action_onehot=action_onehot,
                real_reward=0.0,
                used_proxy=True,
            )
            self.state_encoder.add_action(action_id)
            return StepResult(
                state, state, action_id, action_name, reward,
                old_score, old_score, 0, np.array([], dtype=int), {},
                0.0, False, False, None, True, None, False,
            )

        old_score = self._val_score_from_state(
            state, lambda: self.model.score(self.dataset.X_val, self.dataset.y_val)
        )
        old_n = len(self.dataset.y_train)
        # FIG5_BUDGET_SENSITIVITY_ZERO_BUDGET_V1
        budget = int(np.floor(len(self.dataset.y_train) * self.budget_ratio))

        if action_name == "noop" or budget <= 0:
            indices, modifications = np.array([], dtype=int), {}
        else:
            current = self.selectors[action_name]
            if hasattr(current, "align_correction"):
                current._last_correction_batch = None
                current._explore_repair = True
            try:
                indices, modifications = current.select(self.dataset, self.model, budget)
            finally:
                if hasattr(current, "align_correction"):
                    current._explore_repair = False
            indices = np.asarray(indices, dtype=int)
            indices, modifications = self._filter_protected_clean_indices(action_name, indices, modifications)
            if len(indices) == 0:
                action_name = "noop"
                modifications = {}

        if user_feedback is None and feedback_provider is not None:
            user_feedback = feedback_provider(self, action_id, action_name, indices, modifications)

        user_score = user_feedback.normalized_action_score() if user_feedback is not None else 0.0
        selector_updated = False

        if action_name != "noop" and user_feedback is not None and user_feedback.has_instance_feedback():
            sel = self.selectors.get(action_name)
            if hasattr(sel, "update_with_feedback"):
                sel.update_with_feedback(self.dataset, self.model, indices, modifications, user_feedback)
                selector_updated = True

        if user_feedback is not None and user_feedback.rejected_indices:
            rejected = set(map(int, user_feedback.rejected_indices))
            keep = np.array([int(i) not in rejected for i in indices], dtype=bool)
            indices = indices[keep]
            modifications = dict(modifications)
            if action_name == "relabel" and "new_labels" in modifications:
                modifications["new_labels"] = np.asarray(modifications["new_labels"])[keep]
            if action_name == "augment":
                for k in ["augmented_X", "augmented_y", "augmented_y_clean"]:
                    if k in modifications:
                        modifications[k] = modifications[k][keep]
            if action_name == "repair" and "repaired_X" in modifications:
                modifications["repaired_X"] = np.asarray(modifications["repaired_X"])[keep]
            if len(indices) == 0:
                action_name = "noop"
                modifications = {}

        if user_feedback is not None and action_name == "relabel" and user_feedback.corrected_labels:
            modifications = dict(modifications)
            current = modifications.get("new_labels", self.dataset.y_train[indices])
            labels = np.asarray(current).copy()
            for pos, i in enumerate(indices):
                if int(i) in user_feedback.corrected_labels:
                    labels[pos] = int(user_feedback.corrected_labels[int(i)])
            modifications["new_labels"] = labels

        used_proxy = False

        if True:
            old_dataset = None
            old_model = None
            if action_name == "noop":
                new_dataset = self.dataset
            else:
                # These copies are only needed for real operations/rollback.
                # Avoiding them on proxy/noop steps makes proxy coverage translate
                # into actual wall-clock savings, especially for expensive downstream models.
                old_dataset = self.dataset.copy()
                old_model = copy.deepcopy(self.model)
                new_dataset = apply_operation(self.dataset, action_name, indices, modifications)

            diff_score = None
            diff_prefiltered = False
            shadow_backup = None

            if action_name != "noop":
                dirty_after = self._dirty_indices_after_operation(
                    action_name,
                    old_n,
                    len(new_dataset.y_train),
                    indices,
                )

                if self._use_diff and self._diff_mode == "shadow":
                    # Do not run differential replay for candidates that will be
                    # confirmed by the real downstream model anyway.  This avoids
                    # the previous "diff + full retrain" double cost on Adult
                    # relabel/remove and on positive-feedback augment steps.
                    force_confirm = (
                        action_name in {"relabel", "remove"}
                        or user_score > self._diff_skip_user_threshold
                    )
                    if force_confirm:
                        self.model.fit(new_dataset.X_train, new_dataset.y_train)
                        new_score = self.model.score(new_dataset.X_val, new_dataset.y_val)
                    else:
                        shadow_backup = copy.deepcopy(self._diff_model)
                        diff_score = self._diff_shadow_fit_score(
                            new_dataset, dirty_after, action_name=action_name
                        )
                        should_confirm = self._diff_shadow_should_confirm(
                            action_name, old_score, diff_score, user_score
                        )
                        if not should_confirm:
                            # Cheap rejection: differential replay says the action is
                            # clearly harmful and user/oracle feedback is not positive.
                            # Keep the real model and dataset unchanged.
                            self._diff_model = shadow_backup
                            self._diff_deferred = self._diff_model is None
                            new_score = old_score
                            diff_prefiltered = True
                        else:
                            self.model.fit(new_dataset.X_train, new_dataset.y_train)
                            new_score = self.model.score(new_dataset.X_val, new_dataset.y_val)
                else:
                    self._diff_fit(new_dataset, dirty_after, action_name=action_name)
                    new_score = self.model.score(new_dataset.X_val, new_dataset.y_val)
            else:
                new_score = old_score

            real_reward = compute_reward(
                old_score, new_score, action_name,
                processed_ratio=len(indices) / max(1, len(self.dataset.y_train)),
                user_satisfaction=user_score,
            )

            reverted = False
            if diff_prefiltered:
                reverted = True
                reward = min(real_reward, -0.05)
            elif self.rollback_on_negative and new_score < old_score - self.rollback_tolerance:
                self.dataset = old_dataset
                self.model = old_model
                if self._use_diff and self._diff_mode == "shadow":
                    self._diff_model = shadow_backup
                    self._diff_deferred = self._diff_model is None
                reverted = True
                reward = min(real_reward, 20.0 * (new_score - old_score) - 0.05)
            else:
                self.dataset = new_dataset
                reward = real_reward

            if action_name != "noop" and action_name in self.selectors:
                sel = self.selectors[action_name]
                if hasattr(sel, "update_with_reward"):
                    if hasattr(sel, "align_correction"):
                        sel.align_correction(indices, modifications)
                        sel.update_with_reward(reward, accepted=not reverted)
                    else:
                        sel.update_with_reward(reward)

            if proxy_trainer is not None:
                proxy_trainer.on_step_completed(
                    state=state,
                    action_id=action_id,
                    action_onehot=action_onehot,
                    real_reward=real_reward,
                    used_proxy=False,
                )

            self.state_encoder.add_action(action_id)
            next_state = state
            return StepResult(
                state, next_state, action_id, action_name, reward,
                old_score, new_score, len(indices), indices, modifications,
                user_score, selector_updated, reverted, user_feedback, used_proxy,
                diff_score, diff_prefiltered,
            )

        self.state_encoder.add_action(action_id)
        next_state = state
        return StepResult(
            state, next_state, action_id, action_name, reward,
            old_score, new_score, len(indices), indices, modifications,
            user_score, selector_updated, False, user_feedback, used_proxy,
        )

    @staticmethod
    def _decision_summary(old_dataset, new_dataset, action_name, indices, modifications, user_score):
        """rho(Delta D_t) used by the proxy in Eq. (10)."""
        old_n = max(1, len(old_dataset.y_train))
        new_n = len(new_dataset.y_train)
        old_dist = np.bincount(old_dataset.y_train, minlength=old_dataset.n_classes) / old_n
        new_dist = np.bincount(new_dataset.y_train, minlength=old_dataset.n_classes) / max(1, new_n)
        labels_changed = len(indices) / old_n if action_name == "relabel" else 0.0
        removed = max(0, old_n - new_n) / old_n
        added = max(0, new_n - old_n) / old_n
        feature_shift = 0.0
        if action_name == "repair" and len(indices):
            try:
                before = np.asarray(old_dataset.X_train)[np.asarray(indices, dtype=int)].astype(float)
                after = np.asarray(modifications.get("repaired_X", before)).astype(float)
                feature_shift = float(np.tanh(np.mean(np.abs(after - before))))
            except Exception:
                feature_shift = 0.0
        return np.asarray([
            len(indices) / old_n,
            (new_n - old_n) / old_n,
            float(np.abs(new_dist - old_dist).sum()),
            feature_shift,
            labels_changed,
            removed,
            added,
            float(user_score),
        ], dtype="float32")

    def _quality_and_cost(self, action_name, indices, modifications, user_feedback):
        indices = np.asarray(indices, dtype=int)
        n = max(1, len(self.dataset.y_train))
        if action_name == "noop" or len(indices) == 0:
            self._noop_streak += 1
            return 0.0, 0.1 * self._noop_streak
        self._noop_streak = 0
        diag = compute_diagnostics(self.dataset.X_train, self.dataset.y_train, self.model)
        valid = indices[(indices >= 0) & (indices < n)]
        if action_name == "relabel":
            mass = float(diag.label_noise_scores[valid].sum()) if len(valid) else 0.0
        elif action_name == "repair":
            mass = float(diag.outlier_scores[valid].sum()) if len(valid) else 0.0
        elif action_name == "remove":
            mass = float(np.maximum(diag.label_noise_scores[valid], diag.outlier_scores[valid]).sum()) if len(valid) else 0.0
        else:
            labels = np.asarray(modifications.get("augmented_y", []), dtype=int)
            counts = np.bincount(self.dataset.y_train, minlength=self.dataset.n_classes)
            mass = float(np.sum(1.0 - counts[labels] / max(1, counts.max()))) if len(labels) else 0.0
        eta = float(np.clip(mass / max(1e-8, self._initial_issue_mass.get(action_name, 1.0)), 0.0, 1.0))
        weights = {"remove": 1.5, "augment": 1.0, "repair": 1.2, "relabel": 1.0}
        cost = weights.get(action_name, 1.0) * len(indices) / n
        if user_feedback is not None:
            reviewed = len(getattr(user_feedback, "accepted_indices", []) or []) + len(getattr(user_feedback, "rejected_indices", []) or [])
            cost += 0.25 * reviewed / n
        return eta, float(cost)

    @staticmethod
    def _filter_rejected(action_name, indices, modifications, user_feedback):
        if user_feedback is None or not getattr(user_feedback, "rejected_indices", None):
            return indices, modifications
        rejected = set(map(int, user_feedback.rejected_indices))
        keep = np.array([int(i) not in rejected for i in indices], dtype=bool)
        indices = np.asarray(indices, dtype=int)[keep]
        modifications = dict(modifications)
        keys = {
            "relabel": ["new_labels"],
            "repair": ["repaired_X"],
            "augment": ["augmented_X", "augmented_y", "augmented_y_clean", "augmented_X_clean"],
        }.get(action_name, [])
        for key in keys:
            if key in modifications:
                modifications[key] = np.asarray(modifications[key])[keep]
        return indices, modifications

    def step(
        self,
        action_id,
        action_name,
        feedback_provider=None,
        user_feedback=None,
        precomputed_state=None,
        force_exact_eval=False,
    ):
        """Execute first, then choose proxy or exact downstream evaluation.

        This ordering is essential: Eq. (10) conditions on rho(Delta D_t), so a
        proxy decision cannot be made from only the pre-operation state/action.
        """
        state = precomputed_state if precomputed_state is not None else self.get_state()
        old_score = self._val_score_from_state(
            state, lambda: self.model.score(self.dataset.X_val, self.dataset.y_val)
        )
        requested_action = action_name
        old_n = len(self.dataset.y_train)
        if self.lambda_noise_reduction <= 0.0:
            noise_count_before = None
        elif self._noise_reward_uses_manifest:
            noise_count_before = int(self._current_noise_count)
        else:
            noise_count_before = self._estimated_noise_count(self.dataset, self.model)
        # The paper specifies *at most* 4% per operation.  For a tiny dataset a
        # forced minimum of one can exceed that cap, so zero budget means noop.
        budget = int(np.floor(old_n * self.budget_ratio))

        if action_name == "noop" or budget <= 0:
            action_name = "noop"
            indices, modifications = np.array([], dtype=int), {}
        else:
            current = self.selectors[action_name]
            if hasattr(current, "align_correction"):
                current._last_correction_batch = None
                current._explore_repair = True
            try:
                indices, modifications = current.select(self.dataset, self.model, budget)
            finally:
                if hasattr(current, "align_correction"):
                    current._explore_repair = False
            indices = np.asarray(indices, dtype=int)
            indices, modifications = self._filter_protected_clean_indices(action_name, indices, modifications)
            if len(indices) == 0:
                action_name, modifications = "noop", {}

        if user_feedback is None and feedback_provider is not None:
            user_feedback = feedback_provider(self, action_id, action_name, indices, modifications)
        user_score = user_feedback.normalized_action_score() if user_feedback is not None else 0.0
        selector_updated = False
        if action_name != "noop" and user_feedback is not None and user_feedback.has_instance_feedback():
            selector = self.selectors.get(action_name)
            if hasattr(selector, "update_with_feedback"):
                selector.update_with_feedback(self.dataset, self.model, indices, modifications, user_feedback)
                selector_updated = True
        indices, modifications = self._filter_rejected(action_name, indices, modifications, user_feedback)
        if len(indices) == 0 and action_name != "noop":
            action_name, modifications = "noop", {}
        if user_feedback is not None and action_name == "relabel" and user_feedback.corrected_labels:
            labels = np.asarray(modifications.get("new_labels", self.dataset.y_train[indices])).copy()
            for pos, index in enumerate(indices):
                if int(index) in user_feedback.corrected_labels:
                    labels[pos] = int(user_feedback.corrected_labels[int(index)])
            modifications = dict(modifications)
            modifications["new_labels"] = labels

        eta, operational_cost = self._quality_and_cost(action_name, indices, modifications, user_feedback)
        old_dataset = self.dataset.copy()
        old_model = copy.deepcopy(self.model)
        new_dataset = apply_operation(self.dataset, action_name, indices, modifications)
        decision_summary = self._decision_summary(
            old_dataset, new_dataset, action_name, indices, modifications, user_score
        )
        dirty_after = self._dirty_indices_after_operation(action_name, old_n, len(new_dataset.y_train), indices)
        action_onehot = self._action_onehot(action_id)
        proxy = self.proxy_reward_trainer
        modified_count = max(len(indices), abs(len(new_dataset.y_train) - old_n))
        accumulated_ratio = (self._modified_since_full + modified_count) / max(1, old_n)
        periodic_exact = self._steps_since_exact >= self.exact_eval_interval - 1
        ratio_exact = accumulated_ratio >= self.full_retrain_modified_ratio
        retrain_triggers = []
        if force_exact_eval:
            retrain_triggers.append("early_stop_probe")
        if periodic_exact:
            retrain_triggers.append(f"periodic_interval_{self.exact_eval_interval}")
        if ratio_exact:
            retrain_triggers.append(
                f"modified_ratio_{self.full_retrain_modified_ratio:.2f}"
            )
        if self.transactional_commits:
            retrain_triggers.append("transactional_commits")
        force_exact = (
            bool(force_exact_eval)
            or periodic_exact
            or ratio_exact
            or self.transactional_commits
        )
        use_proxy = (
            proxy is not None and proxy.is_active and action_name != "noop" and not force_exact
            and proxy.should_use_proxy(state, action_onehot, decision_summary)
        )

        diff_score = None
        diff_backup = copy.deepcopy(self._diff_model)
        modality = str(getattr(new_dataset, "modality", "") or "").lower()
        direct_differential = modality in {
            "image", "cifar", "cifar10", "cifar100", "text", "tabular",
        }
        full_retrain_checkpoint = False
        full_retrain_seconds = 0.0
        diff_prefiltered = False
        if (
            action_name != "noop"
            and self.transactional_commits
            and self._use_diff
            and not direct_differential
        ):
            if self._diff_model is None:
                self._diff_model = self._make_differential_model(old_dataset)
                self._diff_deferred = False
            # Preserve the common pre-operation surrogate so repeated rejected
            # proposals do not pay the OOF/full-surrogate initialization cost.
            diff_backup = copy.deepcopy(self._diff_model)
            diff_before, diff_score = self._diff_shadow_delta_gain(
                old_dataset, new_dataset, action_name, indices,
            )
            diff_prefiltered = diff_score <= diff_before + self.commit_min_gain
        if action_name == "noop":
            new_score = old_score
            exact_evaluation = False
        elif diff_prefiltered:
            # Reject cheaply. The exact RF remains untouched and the local
            # surrogate is restored below with the rest of the transaction.
            new_score = old_score
            exact_evaluation = False
        elif use_proxy:
            # Evolve theta_t with the local proximal objective in Eq. (12).
            # If differential training is disabled, preserve correctness with a
            # full fit even though only validation is skipped.
            if self._use_diff:
                self._diff_delta_fit(old_dataset, new_dataset, action_name, indices)
            else:
                self.model.fit(new_dataset.X_train, new_dataset.y_train)
            new_score = proxy.predict_post_performance(state, action_onehot, decision_summary)
            exact_evaluation = False
        elif self._use_diff and direct_differential and not force_exact:
            # Image/text models support direct local updates of the current
            # ResNet/logistic parameters.  Validate that current differential
            # model exactly, but defer full retraining until the shared periodic
            # or accumulated-change checkpoint fires.
            self._diff_delta_fit(old_dataset, new_dataset, action_name, indices)
            new_score = float(self.model.score(new_dataset.X_val, new_dataset.y_val))
            exact_evaluation = True
        else:
            # Exact evaluation doubles as the shared full-retraining checkpoint
            # for differential training and proxy supervision.
            full_model = getattr(self.model, "_base", self.model)
            _t_retrain = time.perf_counter()
            full_model.fit(new_dataset.X_train, new_dataset.y_train)
            full_retrain_seconds = time.perf_counter() - _t_retrain
            self.model = full_model
            if self._use_diff:
                self._diff_model = None
                self._diff_deferred = True
            new_score = float(self.model.score(new_dataset.X_val, new_dataset.y_val))
            exact_evaluation = True
            full_retrain_checkpoint = True

        if self.lambda_noise_reduction <= 0.0:
            noise_count_after = None
        elif self._noise_reward_uses_manifest:
            noise_count_after = self._manifest_noise_count_after(
                old_dataset, new_dataset, action_name, indices, noise_count_before,
            )
        else:
            noise_count_after = self._estimated_noise_count(new_dataset, self.model)
        noise_reduction_ratio = 0.0
        if noise_count_before is not None and noise_count_after is not None:
            noise_reduction_ratio = float(np.clip(
                (noise_count_before - noise_count_after)
                / max(1, self._initial_estimated_noise_count),
                -1.0, 1.0,
            ))
        reward = compute_reward(
            old_score, new_score, action_name,
            processed_ratio=len(indices) / max(1, old_n),
            user_satisfaction=user_score,
            issues_resolved_ratio=eta,
            operational_cost=operational_cost,
            lambda_noise_reduction=self.lambda_noise_reduction,
            noise_reduction_ratio=noise_reduction_ratio,
        )
        reverted = False
        transactional_reject = (
            self.transactional_commits
            and exact_evaluation
            and new_score <= old_score + self.commit_min_gain
        )
        negative_reject = (
            self.rollback_on_negative
            and new_score < old_score - self.rollback_tolerance
        )
        if action_name != "noop" and (
            diff_prefiltered or transactional_reject or negative_reject
        ):
            self.dataset, self.model = old_dataset, old_model
            self._diff_model = diff_backup
            self._diff_deferred = self._diff_model is None
            self._validation_score_override = None
            reverted = True
            if self._noise_reward_uses_manifest:
                noise_count_after = noise_count_before
                noise_reduction_ratio = 0.0
            # A rejected transaction must be a negative learning signal.  The
            # quality term (eta) can otherwise make an action look beneficial
            # even though it was explicitly refused by the commit gate.
            reward = min(float(reward), -0.05)
        else:
            self.dataset = new_dataset
            if self._noise_reward_uses_manifest:
                self._current_noise_count = int(noise_count_after)
            self._validation_score_override = None if exact_evaluation else float(new_score)
            if action_name != "noop":
                self._state_revision += 1

        if action_name != "noop" and action_name in self.selectors:
            selector = self.selectors[action_name]
            if hasattr(selector, "update_with_reward"):
                if hasattr(selector, "align_correction"):
                    selector.align_correction(indices, modifications)
                    selector.update_with_reward(reward, accepted=not reverted)
                else:
                    selector.update_with_reward(reward)

        if exact_evaluation:
            if full_retrain_checkpoint:
                self._steps_since_exact = 0
                self._modified_since_full = 0
            elif not reverted:
                self._steps_since_exact += 1
                self._modified_since_full += modified_count
            if proxy is not None:
                proxy.on_step_completed(
                    state=state, action_id=action_id, action_onehot=action_onehot,
                    decision_summary=decision_summary, exact_score=new_score, used_proxy=False,
                )
        else:
            self._steps_since_exact += 1
            if not reverted:
                self._modified_since_full += modified_count
            if proxy is not None:
                proxy.on_step_completed(
                    state=state, action_id=action_id, action_onehot=action_onehot,
                    decision_summary=decision_summary, exact_score=None, used_proxy=use_proxy,
                )

        if reverted:
            full_retrain_checkpoint = False
            full_retrain_seconds = 0.0

        self.state_encoder.add_action(action_id, reward=reward)
        next_state = self.get_state()
        return StepResult(
            state=state, next_state=next_state, action_id=action_id,
            action_name=action_name, reward=float(reward), old_score=float(old_score),
            new_score=float(new_score), n_processed=len(indices), indices=indices,
            modifications=modifications, user_score=float(user_score),
            selector_updated=selector_updated, reverted=reverted, feedback=user_feedback,
            used_proxy=bool(use_proxy), diff_score=diff_score,
            diff_prefiltered=bool(diff_prefiltered),
            issues_resolved_ratio=eta, operational_cost=operational_cost,
            exact_evaluation=exact_evaluation, decision_summary=decision_summary,
            noise_count_before=noise_count_before,
            noise_count_after=noise_count_after,
            noise_reduction_ratio=noise_reduction_ratio,
            full_retrain_checkpoint=full_retrain_checkpoint,
            full_retrain_seconds=float(full_retrain_seconds),
            full_retrain_triggers=tuple(retrain_triggers) if full_retrain_checkpoint else (),
        )
