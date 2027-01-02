import numpy as np

from argo.data.diagnostics import compute_diagnostics
from argo.selectors.base_selector import BaseSelector
from argo.selectors.ide_module import (
    PseudoLabelPair,
    run_stage1_ilde_warmup,
    warmup_selector_from_stage1_cache,
)
from argo.selectors.oof_consensus import get_oof_probabilities


class SelectorCorrectionConfig:
    """Paper-faithful dual-head switches (ARGO Sec. 3.3 / Sec. 4.1).

    The paper gives Relabel and Repair a *dual-head* selector: a selection head
    pi_sel(d|u) trained by Eq. (6) then Eq. (8), and a correction head
    pi_corr(v_hat|u) trained by Eq. (7) and refined by the reward-gated second
    term of Eq. (8).  Remove and Augment are single-head by design.

    The paper reproduction driver enables these dual-head paths by default.
    """

    __slots__ = ("relabel_correction_head", "repair_reward_updates",
                 "repair_categorical_ce", "correction_blend")

    def __init__(self, relabel_correction_head=True, repair_reward_updates=True,
                 repair_categorical_ce=True, correction_blend=1.0):
        self.relabel_correction_head = bool(relabel_correction_head)
        self.repair_reward_updates = bool(repair_reward_updates)
        self.repair_categorical_ce = bool(repair_categorical_ce)
        self.correction_blend = float(correction_blend)

    def as_dict(self):
        return {
            "relabel_correction_head": self.relabel_correction_head,
            "repair_reward_updates": self.repair_reward_updates,
            "repair_categorical_ce": self.repair_categorical_ce,
            "correction_blend": self.correction_blend,
        }


SELECTOR_CORRECTION_CONFIG = SelectorCorrectionConfig()


def set_selector_correction_config(**kwargs):
    """Install a process-wide dual-head configuration (called by the driver)."""
    global SELECTOR_CORRECTION_CONFIG
    SELECTOR_CORRECTION_CONFIG = SelectorCorrectionConfig(**kwargs)
    return SELECTOR_CORRECTION_CONFIG


def get_selector_correction_config():
    """Read the live configuration.  Read at decision time, never cached."""
    return SELECTOR_CORRECTION_CONFIG


def _metadata_feature_view(dataset, key):
    """Return a bounded semantic feature view declared by the data encoder."""
    try:
        from scipy.sparse import issparse
        if issparse(dataset.X_train):
            Xs = dataset.X_train.tocsr()
            metadata = getattr(dataset, "metadata", None) or {}
            declared = metadata.get(key)
            if declared is None:
                return Xs, np.arange(Xs.shape[1], dtype=int)
            indices = np.asarray(declared, dtype=int)
            indices = indices[(indices >= 0) & (indices < Xs.shape[1])]
            return Xs.tocsc()[:, indices].tocsr(), indices
    except ImportError:
        pass
    X = np.asarray(dataset.X_train)
    if X.ndim == 4:
        means = X.mean(axis=(2, 3))
        stds = X.std(axis=(2, 3))
        dx = np.abs(np.diff(X, axis=3)).mean(axis=(2, 3))
        dy = np.abs(np.diff(X, axis=2)).mean(axis=(2, 3))
        view = np.hstack([means, stds, dx, dy]).astype("float32")
        return view, np.arange(view.shape[1], dtype=int)
    metadata = getattr(dataset, "metadata", None) or {}
    declared = metadata.get(key)
    if declared is None:
        return X, np.arange(X.shape[1], dtype=int)
    indices = np.asarray(declared, dtype=int)
    indices = indices[(indices >= 0) & (indices < X.shape[1])]
    return X[:, indices], indices


class _SelectorMLP:
    """Deterministic sample-conditioned MLP policy."""
    def __init__(self, seed=61):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, np.sqrt(2 / 4), (4, 64))
        self.b1 = np.zeros(64)
        self.w2 = rng.normal(0, np.sqrt(2 / 64), (64, 32))
        self.b2 = np.zeros(32)
        self.w3 = rng.normal(0, np.sqrt(2 / 32), (32, 1))
        self.b3 = np.zeros(1)

    def _layers(self, x):
        h1 = np.maximum(x @ self.w1 + self.b1, 0)
        h2 = np.maximum(h1 @ self.w2 + self.b2, 0)
        return h1, h2, h2 @ self.w3 + self.b3

    def forward(self, x):
        _, h2, logits = self._layers(np.asarray(x, dtype=float).reshape(-1, 4))
        return h2, logits

    def _step(self, x, target, scale, lr):
        h1, h2, logits = self._layers(x)
        prob = 1 / (1 + np.exp(-np.clip(logits[:, 0], -30, 30)))
        dz = ((prob - target) * scale / len(x))[:, None]
        dh2 = (dz @ self.w3.T) * (h2 > 0)
        dh1 = (dh2 @ self.w2.T) * (h1 > 0)
        self.w3 -= lr * (h2.T @ dz)
        self.b3 -= lr * dz.sum(axis=0)
        self.w2 -= lr * (h1.T @ dh2)
        self.b2 -= lr * dh2.sum(axis=0)
        self.w1 -= lr * (x.T @ dh1)
        self.b1 -= lr * dh1.sum(axis=0)

    def fit(self, x, y, epochs=10, lr=.02, weights=None):
        x = np.asarray(x, dtype=float).reshape(-1, 4)
        if not len(x):
            return
        w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
        w = w / (w.mean() + 1e-12)
        for _ in range(max(1, int(epochs))):
            self._step(x, np.asarray(y).reshape(-1), w, lr)

    def reward(self, x, decision, adv, lr=.02):
        x = np.asarray(x, dtype=float).reshape(-1, 4)
        if len(x):
            self._step(x, np.asarray(decision).reshape(-1), float(adv), lr)


def _correction_inputs(model_p, independent_p, observed):
    """C model scores, C cross-fitted scores, observed one-hot, total variation."""
    p = np.asarray(model_p, dtype=float)
    q = p if independent_p is None else np.asarray(independent_p, dtype=float)
    labels = np.asarray(observed, dtype=int).reshape(-1)
    if p.ndim != 2 or p.shape != q.shape or len(p) != len(labels):
        raise ValueError("Misaligned relabel probabilities")
    if np.any((labels < 0) | (labels >= p.shape[1])):
        raise ValueError("Observed label outside model class range")
    if not (np.isfinite(p).all() and np.isfinite(q).all()):
        raise ValueError("Nonfinite class probabilities")
    hot = np.zeros_like(p)
    hot[np.arange(len(p)), labels] = 1.
    return np.column_stack((p, q, hot, .5 * np.abs(p-q).sum(axis=1)))


class _CorrectionMLP:
    """Independent 64/32 ReLU network for class logits or repair values."""
    def __init__(self, in_dim, out_dim, seed=61, categorical=False,
                 change_gate=False):
        self.in_dim, self.out_dim = int(in_dim), int(out_dim)
        self.categorical = categorical
        self.change_gate = bool(change_gate)
        self.class_dim = self.out_dim - int(self.change_gate)
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, np.sqrt(2 / in_dim), (in_dim, 64))
        self.b1 = np.zeros(64)
        self.w2 = rng.normal(0, np.sqrt(2 / 64), (64, 32))
        self.b2 = np.zeros(32)
        self.w3 = np.zeros((32, out_dim))
        self.residual_scale = 1.
        self.b3 = np.zeros(out_dim)

    def _layers(self, x):
        h1 = np.maximum(x @ self.w1 + self.b1, 0)
        h2 = np.maximum(h1 @ self.w2 + self.b2, 0)
        z = h2 @ self.w3 + self.b3
        if self.categorical:
            c = self.class_dim
            base = .30 * x[:, :c] + .70 * x[:, c:2*c]
            z[:, :c] = np.log(np.clip(base, 1e-12, 1.)) + self.residual_scale * z[:, :c]
        return h1, h2, z

    def forward(self, x):
        _, h2, z = self._layers(np.asarray(x, dtype=float))
        return h2, z

    def fit(self, x, y, epochs=20, lr=.01, weights=None):
        x, y = np.asarray(x, dtype=float), np.asarray(y)
        n = len(x)
        if not n:
            return 0.
        w = np.ones(n) if weights is None else np.asarray(weights, dtype=float).reshape(n)
        w = w / (w.mean() + 1e-12)
        for _ in range(max(1, int(epochs))):
            h1, h2, z = self._layers(x)
            if self.categorical:
                c = self.class_dim
                dz = np.zeros_like(z)
                class_logits = z[:, :c]
                p = np.exp(class_logits - class_logits.max(axis=1, keepdims=True))
                p /= p.sum(axis=1, keepdims=True)
                p[np.arange(n), y.astype(int).reshape(n)] -= 1
                dz[:, :c] = p
                if self.change_gate:
                    observed = x[:, 2*c:3*c].argmax(axis=1)
                    target_change = (y.astype(int).reshape(n) != observed).astype(float)
                    gate = 1. / (1. + np.exp(-np.clip(z[:, c], -30., 30.)))
                    dz[:, c] = gate - target_change
            else:
                dz = (z - y.reshape(n, self.out_dim)) / self.out_dim
            dz *= w[:, None] / n
            self.backward(x, h1, h2, dz, lr)
        return float(np.mean(dz * dz))

    def backward(self, x, h1, h2, dz, lr):
        dz = dz * self.residual_scale
        dh2 = (dz @ self.w3.T) * (h2 > 0)
        dh1 = (dh2 @ self.w2.T) * (h1 > 0)
        grads = (x.T @ dh1, dh1.sum(0), h1.T @ dh2, dh2.sum(0), h2.T @ dz, dz.sum(0))
        norm = np.sqrt(sum(np.sum(g*g) for g in grads))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite correction gradient")
        for par, g in zip((self.w1,self.b1,self.w2,self.b2,self.w3,self.b3), grads):
            par -= lr * g / max(1., norm / 5.)
        return norm


class NeuralSelectorBase(BaseSelector):
    """
    Base selector with IDE/ILDE Stage 1 warmup support.

    The warmup() method now runs the full Stage 1 pipeline:
      1. Fit model on noisy data
      2. ILDE Gram-matrix noise transition matrix estimation
      3. High-confidence clean sample identification
      4. Synthetic noise injection → pseudo-label pairs
      5. Supervised selector warmup on pseudo pairs
    """

    def __init__(self):
        self.last_loss = 0.0
        self.last_feedback_loss = None
        self.last_reward_update = None
        self.ilde_result = None
        self._pair_stats = {}
        self._warmup_scale = 1.0
        self._warmup_bias = 0.0
        self._policy_weights = None
        self._selection_head = _SelectorMLP(seed=61)
        self._policy_bias = 0.0
        self._reward_baseline = 0.0
        self._policy_lr = 0.05
        self._last_policy_batch = None
        self._correction_bias = None
        self._relabel_head = None
        self.correction_counts = dict(trained_rows=0, proposed_rows=0, evaluated_rows=0,
                                      committed_changes=0, reward_updates=0)
        self._explore_repair = False
        self._last_correction_batch = None
        # The paper budget is an upper bound.  A selector may abstain when no
        # proposal is reliable enough instead of always consuming the full budget.
        self.selection_threshold = 0.60

    @staticmethod
    def _corr_cfg():
        """Live dual-head configuration (paper Sec. 3.3).  Never cached."""
        return get_selector_correction_config()

    @staticmethod
    def _softmax_rows(logits):
        z = np.asarray(logits, dtype="float64")
        z = z - z.max(axis=-1, keepdims=True)
        np.clip(z, -60.0, 60.0, out=z)
        e = np.exp(z)
        return e / (e.sum(axis=-1, keepdims=True) + 1e-12)

    def _relabel_correction_logits(self, observed, evidence, features=None):
        """pi_corr(v_hat | u) for relabeling.

        Apply the same log-probability offset as supervised training.
        """
        if self._relabel_head is None or features is None:
            return None, False
        if self._relabel_head.class_dim != evidence.shape[1]:
            raise ValueError("Class count changed since correction warmup")
        _, logits = self._relabel_head.forward(features)
        self.correction_counts["proposed_rows"] += len(features)
        return logits, True

    def _relabel_decision(self, logits, observed):
        """Apply a class residual only when the learned gate supports a change."""
        observed = np.asarray(observed, dtype=int)
        c = self._relabel_head.class_dim
        probabilities = self._softmax_rows(logits[:, :c])
        target = probabilities.argmax(axis=1)
        row = np.arange(len(observed))
        margin = probabilities[row, target] - probabilities[row, observed]
        if self._relabel_head.change_gate:
            gate = self._sigmoid(logits[:, c])
        else:
            gate = np.ones(len(observed))
        change = (target != observed) & (gate >= 0.5) & (margin >= 0.15)
        chosen = np.where(change, target, observed)
        return chosen, probabilities, gate

    def warmup(self, dataset, model, clean_y_train=None, epochs=6):
        """
        ILDE-based noise-aware warmup.

        This remains a backward-compatible single-selector entrypoint.  The
        trainer-level fast path uses warmup_from_stage1_cache() so that ED2/ILDE
        detection is computed once and shared across selectors.
        """
        result = run_stage1_ilde_warmup(
            dataset=dataset,
            model=model,
            clean_y_train=clean_y_train,
            epochs=epochs,
            selector=self,
            verbose=False,
            modality=getattr(dataset, "modality", None),
        )
        self.ilde_result = result
        self.last_loss = result.get("pair_loss_final", 1.0)
        # Store the refined clean indices from the final warmup epoch so that
        # differential training can be activated with high-confidence clean data.
        self._clean_indices = result.get("_final_clean_indices")
        return result

    def warmup_from_stage1_cache(self, stage1_cache, dataset, model, epochs=6, verbose=False):
        """Warm up this selector from a shared Stage-1 ILDE/ED2 cache."""
        result = warmup_selector_from_stage1_cache(
            selector=self,
            stage1_cache=stage1_cache,
            dataset=dataset,
            model=model,
            epochs=epochs,
            verbose=verbose,
        )
        self.ilde_result = result
        self.last_loss = result.get("pair_loss_final", 1.0)
        self._clean_indices = result.get("_final_clean_indices")
        return result

    def get_clean_indices(self):
        """Return high-confidence clean indices identified during warmup, or None."""
        return getattr(self, "_clean_indices", None)

    def _loss_score(self, losses):
        losses = np.nan_to_num(np.asarray(losses, dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
        span = float(losses.max() - losses.min()) if losses.size else 0.0
        if span < 1e-8:
            return np.full(len(losses), 0.5, dtype=float)
        return (losses - losses.min()) / (span + 1e-8)

    def warmup_with_pairs(self, pairs, X_all, y_all, model, epochs=2,
                          batch_size=64, lr=0.001, verbose=False,
                          shared_pair_warmup=None, shared_augment_warmup=None):
        """Stage-I BCE warm-up on controlled corruptions (Eq. 6)."""
        del shared_augment_warmup  # used by NeuralAugmentSelector.warmup_from_stage1_cache
        n = len(pairs)
        if n == 0:
            return {"n_pairs": 0, "mean_loss": 0.0, "final_pair_acc": 0.0}

        shared = shared_pair_warmup
        if shared and int(shared.get("X_flat", np.array([])).shape[0]) == n:
            y_clean_arr = np.asarray(shared["y_clean"])
            y_synth_arr = np.asarray(shared["y_synth"])
            noise_types = np.asarray(shared["noise_types"])
            severities = np.asarray(shared["severities"], dtype=float)
            X_flat = np.asarray(shared["X_flat"])
        else:
            y_clean_arr = np.array([p.y_clean for p in pairs])
            y_synth_arr = np.array([p.y_synthetic for p in pairs])
            noise_types = np.array([p.noise_type for p in pairs])
            severities = np.array([p.severity for p in pairs])
            X_flat = np.array([
                p.x.flatten() if p.x.ndim > 1 else p.x
                for p in pairs
            ])

        if isinstance(self, NeuralRelabelSelector):
            target = (noise_types == "label_flip").astype(float)
        elif isinstance(self, NeuralRepairSelector):
            target = np.isin(noise_types, ["feature_corrupt", "outlier"]).astype(float)
        elif isinstance(self, NeuralAugmentSelector):
            # Clean counterparts are useful augmentation seeds; controlled
            # corruptions are negative candidates.  The augmentation selector
            # receives an additional top/bottom utility warm-up below.
            target = (noise_types == "clean").astype(float)
        else:
            target = (noise_types != "clean").astype(float)
        pair_weights = np.maximum(severities, 0.1)

        if shared and shared.get("proba") is not None:
            proba = np.asarray(shared["proba"], dtype=float)
            pred = proba.argmax(axis=1)
            conf = proba.max(axis=1)
            if isinstance(self, NeuralRemoveSelector):
                c_wrong = np.where(pred != y_synth_arr, conf, 0.0)
                pair_losses = np.asarray(shared.get("losses"), dtype=float)
                l_i = self._loss_score(pair_losses)
                score = 0.60 * c_wrong + 0.40 * l_i
                raw = 1.0 - score
            else:
                raw = np.asarray(self._score_batch(X_flat, y_synth_arr, model), dtype=float)
        else:
            raw = np.asarray(self._score_batch(X_flat, y_synth_arr, model), dtype=float)
        raw = np.clip(raw, 0.0, 1.0)
        if isinstance(self, NeuralRepairSelector):
            utility = raw
        elif isinstance(self, NeuralAugmentSelector):
            utility = 1.0 - raw
        else:
            utility = 1.0 - raw

        pair_features=np.column_stack([raw,np.asarray(severities,dtype=float),
            (y_clean_arr != y_synth_arr).astype(float),
            np.isin(noise_types,["feature_corrupt","outlier"]).astype(float)])
        pair_features=np.nan_to_num(pair_features,nan=0.0,posinf=1.0,neginf=0.0)
        pair_features=self._normalise_feature_columns(pair_features)
        self._selection_head=_SelectorMLP(seed=61)
        self._selection_head.fit(pair_features,target,epochs=max(8,int(epochs)*4),
            lr=max(.005,min(.04,float(lr)*8)),weights=pair_weights)
        _,z=self._selection_head.forward(pair_features); prob=self._sigmoid(z[:,0])
        losses=[float(-np.average(target*np.log(prob+1e-8)+(1-target)*np.log(1-prob+1e-8),weights=pair_weights))]
        accuracies=[float(((prob>=.5).astype(float)==target).mean())]
        if verbose: print(f"    [selector MLP warmup] loss={losses[-1]:.4f} acc={accuracies[-1]:.3f}")
        if isinstance(self, NeuralRelabelSelector):
            pair_probs = (shared["proba"] if shared and shared.get("proba") is not None
                          else model.predict_proba(X_flat))
            pair_proba = np.asarray(pair_probs, dtype=float)
            n_classes = pair_proba.shape[1]
            # Match the live Relabel head's four inputs exactly: mismatch,
            # normalized observed-label loss, confidence, and ensemble disagreement.
            if shared and shared.get("proba") is not None:
                pair_losses = np.asarray(shared.get("losses"), dtype=float)
                pair_disagreement = np.asarray(
                    shared.get("disagreement", np.zeros(n, dtype=float)), dtype=float
                )
            else:
                pair_losses = None
                pair_disagreement = None
            pair_pred = pair_proba.argmax(axis=1)
            pair_conf = pair_proba.max(axis=1)
            pair_mismatch = np.where(pair_pred != y_synth_arr, pair_conf, 0.0)
            if pair_losses is None:
                try:
                    pair_losses = np.asarray(model.losses(X_flat, y_synth_arr), dtype=float)
                except Exception:
                    pair_losses = -np.log(
                        np.clip(pair_proba[np.arange(n), y_synth_arr.astype(int)], 1e-8, 1.0)
                    )
            pair_loss_score = self._loss_score(pair_losses)
            if pair_disagreement is None:
                try:
                    _, pair_disagreement = model.predict_proba_ensemble(X_flat, n_ensemble=5)
                except Exception:
                    pair_disagreement = np.zeros(n, dtype=float)
            relabel_x=np.column_stack([pair_mismatch,pair_loss_score,pair_conf,pair_disagreement])
            relabel_x=np.clip(np.nan_to_num(relabel_x,nan=0.0,posinf=1.0,neginf=0.0),0.0,1.0)
            self._selection_head.fit(relabel_x,target,epochs=max(8,int(epochs)*4),
                                     lr=max(.005,min(.04,float(lr)*8)),weights=pair_weights)
            independent = getattr(self, "_pair_independent", None)
            self._pair_independent = None
            correction_x = _correction_inputs(pair_proba, independent, y_synth_arr)
            changed = y_synth_arr != y_clean_arr
            corr_weights = pair_weights.astype(float).copy()
            if changed.any() and not changed.all():
                for mask in (changed, ~changed):
                    corr_weights[mask] /= corr_weights[mask].sum()
            self._relabel_head = _CorrectionMLP(correction_x.shape[1], n_classes + 1,
                                                seed=61, categorical=True,
                                                change_gate=True)
            self._relabel_head.residual_scale = float(self._corr_cfg().correction_blend)
            self.correction_counts["trained_rows"] += len(correction_x)
            self._relabel_head.fit(correction_x,y_clean_arr,epochs=max(20,int(epochs)*8),
                                   lr=max(.005,min(.03,float(lr)*6)),weights=corr_weights)
        self._pair_stats = {
            "n_pairs": n,
            "mean_loss": self.last_loss,
            "final_pair_acc": float(np.mean(accuracies[-max(1, len(accuracies) // 4):])) if accuracies else 0.0,
            "noise_type_counts": {
                "label_flip": int((noise_types == "label_flip").sum()),
                "feature_corrupt": int((noise_types == "feature_corrupt").sum()),
                "outlier": int((noise_types == "outlier").sum()),
            },
        }
        return self._pair_stats

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

    @staticmethod
    def _normalise_feature_columns(features):
        features = np.asarray(features, dtype="float32")
        if features.ndim == 1:
            features = features[:, None]
        lo = np.nanmin(features, axis=0)
        hi = np.nanmax(features, axis=0)
        return np.nan_to_num((features - lo) / (hi - lo + 1e-8), nan=0.0)

    def _rank_with_policy(self, candidate_indices, features, heuristic, budget):
        """Rank candidates and cache Bernoulli decisions for Eq. (8)."""
        candidate_indices = np.asarray(candidate_indices, dtype=int)
        if len(candidate_indices) == 0:
            return candidate_indices
        features=np.clip(np.nan_to_num(features,nan=0.0,posinf=1.0,neginf=0.0),0.0,1.0)
        heuristic = np.clip(np.asarray(heuristic, dtype=float), 1e-4, 1.0 - 1e-4)
        if features.shape[1] < 4: features=np.pad(features,((0,0),(0,4-features.shape[1])))
        elif features.shape[1] > 4: features=features[:,:4]
        _,logits=self._selection_head.forward(features); probability=self._sigmoid(logits[:,0])
        # Tabular subclasses can blend a calibrated operation heuristic with
        # the learned selection head and abstain below the paper's budget cap.
        # Non-tabular selectors retain the original head-only, full-budget path.
        rank_weight=float(np.clip(getattr(self, 'policy_rank_weight',1.0),0.0,1.0))
        rank_score=rank_weight*probability+(1.0-rank_weight)*heuristic
        budget_scale=float(np.clip(getattr(self, 'selection_budget_scale',1.0),0.0,1.0))
        requested=max(0,int(budget))
        # The paper budget is a cap, not a quota.  Respect the selector's
        # confidence threshold so unreliable proposals can abstain instead of
        # being forced to consume the full operation budget.
        selection_threshold=float(np.clip(
            getattr(self, 'selection_threshold', 0.0), 0.0, 1.0,
        ))
        # Admission is based on the operation-specific calibrated heuristic;
        # the learned head ranks candidates only after that correctness gate.
        # This keeps an untrained/random policy head from vetoing an obvious
        # repair, while still allowing a selector to abstain on weak evidence.
        eligible=np.where(heuristic >= selection_threshold)[0]
        k=min(len(eligible),int(np.ceil(requested*budget_scale)))
        if k:
            eligible_score=rank_score[eligible]
            ranked=np.argpartition(eligible_score,-k)[-k:]
            ranked=ranked[np.argsort(eligible_score[ranked])[::-1]]
            local=eligible[ranked]
        else: local=np.array([],dtype=int)
        selected = np.zeros(len(candidate_indices), dtype="float32")
        selected[local] = 1.0

        # Keep selected examples plus a bounded set of negatives for policy updates.
        negative = np.where(selected == 0)[0]
        if len(negative) > max(4 * k, 64):
            negative = np.random.default_rng(42).choice(negative, size=max(4 * k, 64), replace=False)
        keep = np.concatenate([local, negative])
        self._last_policy_batch = {
            "candidate_indices": candidate_indices[keep],
            "features": features[keep],
            "decisions": selected[keep],
            "probabilities": probability[keep],
        }
        return candidate_indices[local]

    def _score_batch(self, X_batch, y_synth_batch, model):
        """
        Compute per-sample noise suspicion score for a batch.

        Subclasses override this to implement selector-specific scoring logic.
        Higher returned score → more suspicious (needs correction).

        Base implementation: confidence-based scoring.
        """
        try:
            proba = model.predict_proba(X_batch)
            pred = proba.argmax(axis=1)
            conf = proba.max(axis=1)
            score = np.where(pred != y_synth_batch, conf, 1 - conf)
            return 1.0 - score
        except Exception:
            return np.full(len(X_batch), 0.5)

    def update_with_feedback(self, dataset, model, indices, modifications, feedback):
        if feedback is None:
            return
        self.last_feedback_loss = 1.0 - feedback.acceptance_rate()
        batch = self._last_policy_batch
        if batch is None:
            return
        accepted = set(map(int, getattr(feedback, "accepted_indices", []) or []))
        rejected = set(map(int, getattr(feedback, "rejected_indices", []) or []))
        if not accepted and not rejected:
            return
        mask = np.array([int(i) in accepted or int(i) in rejected for i in batch["candidate_indices"]])
        if not mask.any():
            return
        target = np.array([1.0 if int(i) in accepted else 0.0 for i in batch["candidate_indices"][mask]])
        error = target - batch["probabilities"][mask]
        self._selection_head.fit(batch["features"][mask], target, epochs=1, lr=self._policy_lr)
        corr = self._last_correction_batch
        labels = getattr(feedback, "corrected_labels", None)
        if labels and self._relabel_head is not None and corr is not None:
            for k, row in enumerate(corr["indices"]):
                if int(row) in labels:
                    self._relabel_head.fit(corr["features"][k:k+1], [labels[int(row)]],
                                           epochs=1, lr=self._policy_lr)

    def align_correction(self, indices, modifications):
        """Discard filtered rows and externally overridden proposals before reward."""
        c = self._last_correction_batch
        if c is None:
            return
        lookup = {int(v): i for i, v in enumerate(c["indices"])}
        keep = []
        for j, row in enumerate(indices):
            k = lookup.get(int(row))
            if k is None:
                continue
            if "chosen" in c and modifications["new_labels"][j] != c["chosen"][k]:
                continue
            if "gradient" in c and not np.allclose(modifications["repaired_X"][j],
                                                     c["values"][k], equal_nan=True):
                continue
            keep.append(k)
        self._last_correction_batch = {key: val[keep] for key,val in c.items()} if keep else None

    def update_with_reward(self, reward, accepted=True):
        self.last_reward_update = float(reward)
        batch = self._last_policy_batch
        corr = self._last_correction_batch
        self._last_correction_batch = None
        if batch is None:
            return
        advantage = float(reward) - self._reward_baseline
        self._reward_baseline = 0.9 * self._reward_baseline + 0.1 * float(reward)
        self._selection_head.reward(batch["features"], batch["decisions"], advantage, lr=self._policy_lr)
        if corr is None:
            return
        x = corr["features"]
        self.correction_counts["evaluated_rows"] += len(x)
        if accepted:
            self.correction_counts["committed_changes"] += int(corr["changed"].sum())
        # Rollbacks must never reinforce a proposal when the baseline is negative.
        adv = np.clip(advantage if accepted else min(advantage, float(reward), 0.), -2., 2.)
        if not adv:
            return
        if "gradient" in corr:
            if not self._corr_cfg().repair_reward_updates:
                return
            head = self._repair_head
            dz = corr["gradient"] / max(1, corr["mask"].sum())
        else:
            head = self._relabel_head
            # Signed cross-entropy surrogate for greedy categorical decisions.
            class_grad = corr["probabilities"].copy()
            class_grad[np.arange(len(x)), corr["chosen"]] -= 1.
            if head.change_gate:
                dz = np.column_stack((class_grad,
                    corr["gate"] - corr["changed"].astype(float)))
            else:
                dz = class_grad
            dz /= len(x)
        h1, h2, _ = head._layers(x)
        if head.backward(x, h1, h2, adv * dz, .002 if "gradient" in corr else .01):
            self.correction_counts["reward_updates"] += 1

    def stats(self):
        base = {
            "last_loss": self.last_loss,
            "last_feedback_loss": self.last_feedback_loss,
            "correction_counts": self.correction_counts.copy(),
            "last_reward_update": self.last_reward_update,
            "reward_baseline": float(self._reward_baseline),
            "policy_weight_norm": (
                0.0 if self._policy_weights is None else float(np.linalg.norm(self._policy_weights))
            ),
            "warmup_scale": float(self._warmup_scale),
            "warmup_bias": float(self._warmup_bias),
            "selection_threshold": float(self.selection_threshold),
            "relabel_correction_head_active": bool(
                self._corr_cfg().relabel_correction_head
                and self._relabel_head is not None
            ),
        }
        if self.ilde_result:
            base["ilde_pair_loss"] = self.ilde_result.get("pair_loss_final")
            base["ilde_n_pairs_mean"] = self.ilde_result.get("n_pairs_mean", 0)
            base["ilde_clean_samples_mean"] = self.ilde_result.get("n_clean_samples_mean", 0)
        base["pair_stats"] = self._pair_stats
        # Persist learned selector/correction parameters in the run's selector_stats
        # so a saved run records the exact learned heads, not only their losses.
        base["selection_head"] = {
            "seed": 61, "input_dim": 4, "hidden_dim": int(self._selection_head.w1.shape[1]),
            "hidden_dims": [64, 32], "activation": "relu",
            "w3": self._selection_head.w3.tolist(), "b3": self._selection_head.b3.tolist(),
            "w1": self._selection_head.w1.tolist(), "b1": self._selection_head.b1.tolist(),
            "w2": self._selection_head.w2.tolist(), "b2": self._selection_head.b2.tolist(),
        }
        if self._relabel_head is not None:
            base["relabel_correction_head"] = {
                "seed": 61, "loss": "cross_entropy", "input_dim": self._relabel_head.in_dim,
                "output_dim": self._relabel_head.out_dim,
                "base_weights": [.30,.70], "residual_scale": self._relabel_head.residual_scale,
                "hidden_dims": [64, 32],
                "w3": self._relabel_head.w3.tolist(), "b3": self._relabel_head.b3.tolist(),
                "w1": self._relabel_head.w1.tolist(), "b1": self._relabel_head.b1.tolist(),
                "w2": self._relabel_head.w2.tolist(), "b2": self._relabel_head.b2.tolist(),
            }
        return base


class NeuralRemoveSelector(NeuralSelectorBase):
    """Remove selector: identifies samples that should be deleted."""

    def __init__(self):
        super().__init__()
        self.selection_threshold = 0.75

    def _score_batch(self, X_batch, y_synth_batch, model):
        """Remove-specific scoring: emphasizes loss + confidence disagreement.

        Following §4.1.3 weighting: s_i^remove = 0.60 * c_i^wrong + 0.40 * l_i
        """
        n = len(X_batch)
        proba = model.predict_proba(X_batch)
        pred = proba.argmax(axis=1)
        conf = proba.max(axis=1)
        c_wrong = np.where(pred != y_synth_batch, conf, 0.0)

        try:
            losses = model.losses(X_batch, y_synth_batch)
            l_i = (losses - losses.min()) / (losses.max() - losses.min() + 1e-8)
        except Exception:
            l_i = np.ones(n) * 0.5

        score = 0.60 * c_wrong + 0.40 * l_i
        return 1.0 - score

    def select(self, dataset, model, budget):
        diagnostic_X, _ = _metadata_feature_view(dataset, "diagnostic_feature_indices")
        diag = compute_diagnostics(
            diagnostic_X, dataset.y_train, model, model_X=dataset.X_train,
        )
        y = np.asarray(dataset.y_train, dtype=int)
        oof = get_oof_probabilities(dataset)
        if oof is not None:
            pred = oof.argmax(axis=1)
            confidence = oof.max(axis=1)
            observed_probability = oof[np.arange(len(y)), y]
            label_noise = np.where(pred != y, confidence, 1.0 - observed_probability)
            losses = -np.log(np.clip(observed_probability, 1e-8, 1.0))
        else:
            proba = model.predict_proba(dataset.X_train)
            pred = proba.argmax(axis=1)
            confidence = proba.max(axis=1)
            observed_probability = proba[np.arange(len(y)), y]
            label_noise = np.where(pred != y, confidence, 0.0)
            losses = model.losses(dataset.X_train, dataset.y_train)
        loss_score = (losses - losses.min()) / (losses.max() - losses.min() + 1e-8)
        score = 0.6 * label_noise + 0.4 * loss_score
        features = np.column_stack([
            label_noise, diag.outlier_scores, loss_score,
            np.full(len(losses), diag.estimated_label_noise_ratio),
        ])
        # Feature outliers belong to Repair.  Removing a rare but correctly
        # labelled row merely because it is unusual destroys class coverage.
        # Remove only rows for which a training-only OOF model gives strong
        # evidence that the observed label is wrong.
        candidates = np.where(
            (pred != y) & (confidence >= 0.75) & (observed_probability <= 0.25)
        )[0]
        idx = self._rank_with_policy(
            candidates, features[candidates], score[candidates], budget,
        )
        return idx, {}


class NeuralRelabelSelector(NeuralSelectorBase):
    """Relabel selector: identifies samples whose labels should be corrected."""

    def prepare_correction_evidence(self, dataset, pairs):
        self._pair_independent = None
        indices = np.array([getattr(pair, "source_index", -1) for pair in pairs], int)
        if (indices < 0).any():
            return
        aux = get_oof_probabilities(dataset)
        if aux is not None:
            self._pair_independent = aux[indices]

    def __init__(self):
        super().__init__()
        self.selection_threshold = 0.70

    def _loss_score(self, losses):
        """Normalize per-row losses to [0, 1]; subclasses may override.

        Text corpora have heavy-tailed loss distributions where min-max
        normalization compresses almost every candidate toward 0, so
        TextRelabelSelector overrides this with rank normalization.
        """
        losses = np.nan_to_num(np.asarray(losses, dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
        span = float(losses.max() - losses.min()) if losses.size else 0.0
        if span < 1e-8:
            return np.full(len(losses), 0.5, dtype=float)
        return (losses - losses.min()) / (span + 1e-8)

    def _score_batch(self, X_batch, y_synth_batch, model):
        """Relabel-specific scoring: combines confidence, loss, and ensemble disagreement.

        Following §4.1.3 weighting:
          s_i^relabel = 0.35 * c_i^wrong + 0.30 * l_i + 0.35 * d_i
        """
        n = len(X_batch)
        proba = model.predict_proba(X_batch)
        pred = proba.argmax(axis=1)
        conf = proba.max(axis=1)
        c_wrong = np.where(pred != y_synth_batch, conf, 0.0)

        try:
            losses = model.losses(X_batch, y_synth_batch)
            l_i = (losses - losses.min()) / (losses.max() - losses.min() + 1e-8)
        except Exception:
            l_i = np.ones(n) * 0.5

        try:
            if hasattr(model, "predict_proba_ensemble"):
                _, disagreement = model.predict_proba_ensemble(X_batch, n_ensemble=5)
            else:
                disagreement = np.zeros(n)
        except Exception:
            disagreement = np.zeros(n)

        score = 0.35 * c_wrong + 0.30 * l_i + 0.35 * disagreement
        return 1.0 - score

    def select(self, dataset, model, budget):
        proba = np.asarray(model.predict_proba(dataset.X_train), dtype=float)
        y = np.asarray(dataset.y_train, dtype=int)
        oof = get_oof_probabilities(dataset)
        ensemble_disagreement = None
        if oof is None or oof.shape != proba.shape:
            try:
                ensemble_proba, ensemble_disagreement = model.predict_proba_ensemble(
                    dataset.X_train, n_ensemble=5,
                )
                ensemble_proba = np.asarray(ensemble_proba, dtype=float)
            except Exception:
                ensemble_proba = proba
                ensemble_disagreement = np.zeros(len(y), dtype=float)
            if ensemble_proba.shape == proba.shape:
                oof = ensemble_proba
                independent_consensus = (
                    (ensemble_proba.argmax(axis=1) == proba.argmax(axis=1))
                    & (np.asarray(ensemble_disagreement) <= 0.20)
                )
            else:
                oof = proba
                independent_consensus = np.ones(len(y), dtype=bool)
        else:
            independent_consensus = oof.argmax(axis=1) == proba.argmax(axis=1)
        combined = 0.70 * oof + 0.30 * proba
        pred = combined.argmax(axis=1)
        conf = combined.max(axis=1)
        observed_probability = combined[np.arange(len(y)), y]
        margin = conf - observed_probability
        losses = -np.log(np.clip(observed_probability, 1e-8, 1.0))
        loss_score = self._loss_score(losses)

        if ensemble_disagreement is not None:
            disagreement = np.asarray(ensemble_disagreement, dtype=float)
        elif hasattr(model, "predict_proba_ensemble"):
            _, disagreement = model.predict_proba_ensemble(dataset.X_train, n_ensemble=5)
        else:
            disagreement = np.zeros(len(dataset.y_train))

        mismatch = np.where(pred != y, conf, 0.0)
        score = np.clip(0.35 * mismatch + 0.30 * loss_score + 0.35 * disagreement, 0.0, 1.0)
        features = np.column_stack([mismatch, loss_score, conf, disagreement])
        candidates = np.where(
            independent_consensus & (pred != y) & (conf >= 0.65) & (margin >= 0.15)
        )[0]
        idx = self._rank_with_policy(
            candidates, features[candidates], score[candidates], budget,
        )
        observed = y[idx]
        evidence = combined[idx]
        correction_x = _correction_inputs(proba[idx], oof[idx], observed)
        corr_logits, corr_ok = (
            self._relabel_correction_logits(observed, evidence, correction_x)
            if (len(idx) and self._corr_cfg().relabel_correction_head)
            else (None, False)
        )
        if corr_ok:
            new_labels, correction_proba, change_gate = self._relabel_decision(
                corr_logits, observed,
            )
        else:
            correction_proba = evidence
            new_labels = pred[idx]
        self._last_correction_batch = {
            "observed": observed.copy(), "chosen": new_labels.copy(),
            "probabilities": correction_proba.copy(),
            "features": correction_x, "indices": idx.copy(), "changed": new_labels != observed,
            "gate": change_gate.copy(),
        } if len(idx) and corr_ok else None
        return idx, {"new_labels": new_labels}


class NeuralAugmentSelector(NeuralSelectorBase):
    """Augment selector: identifies clean samples to synthesize variants from."""

    def __init__(self, noise_scale=0.01):
        super().__init__()
        self.selection_threshold = 0.60
        self.noise_scale = noise_scale
        self.rng = np.random.default_rng(42)

    def warmup_from_stage1_cache(self, stage1_cache, dataset, model, epochs=6, verbose=False):
        """Stage-I initialization from top/bottom candidate utility.

        Section 4.1 initializes augmentation from class balance, uncertainty,
        and coverage heuristics.  Controlled corruptions remain useful negative
        examples, but they are not a replacement for ranking the real candidate
        pool, so this method performs both pieces of supervision.
        """
        shared_aug = stage1_cache.get("_shared_augment_warmup")
        result = super().warmup_from_stage1_cache(
            stage1_cache, dataset, model, epochs=epochs, verbose=verbose
        )
        X_candidates = getattr(dataset, "X_aug_pool", None)
        y_candidates = getattr(dataset, "y_aug_pool", None)
        if X_candidates is None or y_candidates is None or len(y_candidates) == 0:
            X_candidates = dataset.X_train
            y_candidates = dataset.y_train
        y_candidates = np.asarray(y_candidates, dtype=int)
        if shared_aug and shared_aug.get("proba") is not None:
            proba = np.asarray(shared_aug["proba"], dtype=float)
            confidence = proba.max(axis=1)
            uncertainty = 1.0 - confidence
        else:
            try:
                proba = np.asarray(model.predict_proba(X_candidates), dtype=float)
                confidence = proba.max(axis=1)
                uncertainty = 1.0 - confidence
            except Exception:
                confidence = np.full(len(y_candidates), 0.5, dtype=float)
                uncertainty = np.full(len(y_candidates), 0.5, dtype=float)
        counts = np.bincount(dataset.y_train, minlength=dataset.n_classes)
        balance = 1.0 - counts[y_candidates] / max(1.0, float(counts.max()))
        try:
            arr = np.asarray(X_candidates, dtype=float)
            if arr.ndim > 2:
                arr = arr.reshape(len(arr), -1)
            centre = np.nanmedian(arr, axis=0)
            distance = np.nanmean(np.abs(arr - centre), axis=1)
            distance = (distance - np.nanmin(distance)) / (
                np.nanmax(distance) - np.nanmin(distance) + 1e-8
            )
            coverage = np.nan_to_num(distance, nan=0.0)
        except Exception:
            coverage = np.zeros(len(y_candidates), dtype=float)
        utility = np.clip(0.4 * balance + 0.35 * uncertainty + 0.25 * coverage, 0.0, 1.0)
        order = np.argsort(utility)
        edge = max(1, min(len(order) // 4, 4096))
        chosen = np.concatenate([order[:edge], order[-edge:]])
        target = np.concatenate([np.zeros(edge), np.ones(edge)])
        candidate_features=np.column_stack([balance,uncertainty,confidence,coverage])
        candidate_features=np.clip(np.nan_to_num(candidate_features,nan=0.0,posinf=1.0,neginf=0.0),0.0,1.0)
        self._selection_head.fit(candidate_features[chosen],target,epochs=max(8,int(epochs)*4),lr=.02)
        x = utility[chosen] - 0.5
        losses = []
        for _ in range(max(1, int(epochs))):
            logits = self._warmup_scale * x + self._warmup_bias
            prob = self._sigmoid(logits)
            error = prob - target
            self._warmup_scale -= 0.05 * float(np.mean(error * x))
            self._warmup_bias -= 0.05 * float(np.mean(error))
            losses.append(float(-np.mean(
                target * np.log(prob + 1e-8)
                + (1.0 - target) * np.log(1.0 - prob + 1e-8)
            )))
        self.last_loss = losses[-1]
        result["augmentation_candidate_warmup"] = {
            "epochs": max(1, int(epochs)),
            "candidate_count": int(len(y_candidates)),
            "positive_count": int(edge),
            "negative_count": int(edge),
            "loss": float(self.last_loss),
        }
        result["pair_loss_final"] = float(self.last_loss)
        self.ilde_result = result
        return result

    def _score_batch(self, X_batch, y_synth_batch, model):
        """Augment-specific scoring: prefer clean, high-confidence samples."""
        n = len(X_batch)
        proba = model.predict_proba(X_batch)
        pred = proba.argmax(axis=1)
        conf = proba.max(axis=1)
        agree = np.where(pred == y_synth_batch, conf, 1 - conf)

        try:
            losses = model.losses(X_batch, y_synth_batch)
            l_i = (losses - losses.min()) / (losses.max() - losses.min() + 1e-8)
            clean_signal = 1.0 - l_i
        except Exception:
            clean_signal = np.ones(n) * 0.5

        try:
            if hasattr(model, "predict_proba_ensemble"):
                _, disagreement = model.predict_proba_ensemble(X_batch, n_ensemble=5)
            else:
                disagreement = np.zeros(n)
            agree_signal = 1.0 - disagreement
        except Exception:
            agree_signal = np.ones(n) * 0.5

        score = 0.35 * agree + 0.35 * clean_signal + 0.30 * agree_signal
        return 1.0 - score

    def select(self, dataset, model, budget):
        proba = np.asarray(model.predict_proba(dataset.X_train), dtype=float)
        pred = proba.argmax(axis=1)
        confidence = proba.max(axis=1)
        y = np.asarray(dataset.y_train, dtype=int)
        oof = get_oof_probabilities(dataset)
        if oof is not None and oof.shape == proba.shape:
            oof_pred = oof.argmax(axis=1)
            oof_conf = oof.max(axis=1)
            clean_idx = np.where(
                (pred == y) & (oof_pred == y) & (oof_conf >= 0.65)
            )[0]
            confidence = 0.30 * confidence + 0.70 * oof_conf
        else:
            # Without an independent training-only prediction, augmentation is
            # deliberately conservative to avoid amplifying noisy labels.
            clean_idx = np.where((pred == y) & (confidence >= 0.85))[0]
        if len(clean_idx) == 0:
            return np.array([], dtype=int), {"augmented_X": dataset.X_train[:0], "augmented_y": dataset.y_train[:0]}

        counts = np.bincount(dataset.y_train, minlength=dataset.n_classes)
        inv_freq = 1.0 / (counts[dataset.y_train[clean_idx]] + 1e-8)
        inv_freq = inv_freq / (inv_freq.max() + 1e-8)
        try:
            losses = model.losses(dataset.X_train[clean_idx], dataset.y_train[clean_idx])
            uncertainty = 1.0 - confidence[clean_idx]
        except Exception:
            losses = np.zeros(len(clean_idx))
            uncertainty = 1.0 - confidence[clean_idx]
        loss_score = (losses - losses.min()) / (losses.max() - losses.min() + 1e-8)
        utility = np.clip(0.45 * inv_freq + 0.30 * uncertainty + 0.25 * (1.0 - loss_score), 0.0, 1.0)
        features = np.column_stack([inv_freq, uncertainty, confidence[clean_idx], 1.0 - loss_score])
        idx = self._rank_with_policy(clean_idx, features, utility, budget)

        X_aug = np.asarray(dataset.X_train[idx]).copy()
        metadata = getattr(dataset, "metadata", None) or {}
        repairable = np.asarray(metadata.get("repairable_feature_indices", []), dtype=int)
        repairable = repairable[(repairable >= 0) & (repairable < X_aug.shape[1])]
        if len(repairable):
            source = np.asarray(dataset.X_train, dtype=float)[:, repairable]
            q25, q75 = np.nanquantile(source, [0.25, 0.75], axis=0)
            robust_scale = np.maximum(q75 - q25, 1e-6)
            perturbation = self.rng.normal(
                0.0, self.noise_scale,
                size=(len(idx), len(repairable)),
            ) * robust_scale
            X_aug[:, repairable] = X_aug[:, repairable] + perturbation
        mods = {"augmented_X": X_aug, "augmented_y": dataset.y_train[idx]}
        return idx, mods


class NeuralRepairSelector(NeuralSelectorBase):
    """Repair selector: identifies samples with anomalous features to repair."""

    def __init__(self):
        super().__init__()
        self.selection_threshold = 0.70
        self._repair_head = self._codec = None
        self._repair_correction_loss = None
        self._repair_cat_support = {}
        self._language = []

    def prepare_correction_evidence(self, dataset, pairs):
        names = getattr(dataset, "feature_names", None)
        self._language = [j for j, name in enumerate(names if names is not None else [])
                          if str(name).startswith("language=")]

    def warmup_with_pairs(self, pairs, X_all, y_all, model, epochs=2,
                          batch_size=64, lr=.001, verbose=False, **shared):
        from .masked_corr import MaskedRepair
        result = super().warmup_with_pairs(pairs, X_all, y_all, model, epochs=epochs,
            batch_size=batch_size, lr=lr, verbose=verbose, **shared)
        examples = [p for p in pairs if p.noise_type in ("feature_corrupt","outlier","clean")
                    and getattr(p, "x_clean", None) is not None]
        if not examples:
            raise ValueError("Repair warmup requires paired training features")
        raw = np.stack([np.asarray(p.x, float).ravel() for p in examples])
        clean = np.stack([np.asarray(p.x_clean, float).ravel() for p in examples])
        clean[~np.isfinite(clean)] = np.nan
        cats = self._infer_categorical_columns(clean) if self._corr_cfg().repair_categorical_ce else []
        self._codec = MaskedRepair(clean, cats, _CorrectionMLP, self._language)
        self._repair_head = self._codec.net
        self._repair_cat_support = {j:set(v) for j,v in self._codec.levels.items()}
        self._repair_correction_loss = self._codec.fit(raw, clean, max(30, epochs*5))
        self.correction_counts["trained_rows"] += len(raw)
        result["correction_loss"] = self._repair_correction_loss
        return result

    def _correct_cells(self, X, idx, mask, onehot=None):
        self._last_correction_batch = None
        raw = np.asarray(X[idx], dtype=float)
        if not mask.any():
            return raw
        if self._codec is None:
            raise RuntimeError("Repair requires Stage I training before use")
        values, batch = self._codec.propose(raw, mask, self._explore_repair, onehot)
        values = values.astype(X.dtype)
        changed = mask & ~np.isclose(raw, values, equal_nan=True)
        self._last_correction_batch = dict(batch, indices=idx.copy(), values=values.copy(),
                                           changed=changed)
        self.correction_counts["proposed_rows"] += len(raw)
        return values

    @staticmethod
    def _infer_categorical_columns(clean, max_levels=20):
        """Integer-valued, low-cardinality columns are treated as categorical.

        Eq. (7) prescribes cross-entropy for categorical attributes and MSE for
        numerical ones, so the head must know which is which.  No schema is
        carried in dataset.metadata, so infer it from the clean side of the
        Stage-I pairs.
        """
        clean = np.asarray(clean, dtype="float64")
        n = max(1, len(clean))
        budget = max(2, min(max_levels, int(0.05 * n) + 2))
        cat = []
        for j in range(clean.shape[1]):
            col = clean[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                continue
            if not np.allclose(finite, np.round(finite)):
                continue
            levels = np.unique(np.round(finite).astype("int64"))
            if 2 <= levels.size <= budget:
                cat.append(j)
        return np.asarray(cat, dtype=int)

    def _categorical_outlier_cells(self, repair_view, repairable):
        """Cells whose categorical level lies outside the Stage-I clean support.

        The numeric ``z > 3`` gate cannot see a categorical level swap:
        replacing one valid code with another barely moves the standardised
        residual, yet Eq. (7) prescribes cross-entropy for categorical
        attributes.  Those cells are nominated by the CE head's own support
        instead, which is the only corruption evidence it was fitted with.
        Returned column indices are LOCAL to ``repairable``.
        """
        support = getattr(self, "_repair_cat_support", None)
        if not self._repair_cat_support or not support:
            return np.empty((0, 2), dtype="int64")
        repairable = np.asarray(repairable).reshape(-1).astype("int64")
        local_of = {int(c): k for k, c in enumerate(repairable.tolist())}
        view = np.nan_to_num(np.asarray(repair_view, dtype="float64"))
        if view.ndim != 2 or view.shape[0] == 0:
            return np.empty((0, 2), dtype="int64")
        out_rows, out_cols = [], []
        for col, levels in support.items():
            k = local_of.get(int(col))
            if k is None or not levels:
                continue
            observed = np.round(view[:, k]).astype("int64")
            allowed = np.fromiter(levels, dtype="int64", count=len(levels))
            bad = np.where(~np.isin(observed, allowed))[0]
            if bad.size:
                out_rows.append(bad.astype("int64"))
                out_cols.append(np.full(bad.size, k, dtype="int64"))
        if not out_rows:
            return np.empty((0, 2), dtype="int64")
        return np.column_stack([np.concatenate(out_rows), np.concatenate(out_cols)])

    def _score_batch(self, X_batch, y_synth_batch, model):
        """Repair-specific scoring: based on MAD outlier detection.

        Following §5.2: o_i = (1/d) Σ_j min(|x_ij - med_j| / MAD_j, 10)
        """
        try:
            Xd = np.asarray(X_batch)
            if Xd.ndim > 2:
                Xd = Xd.reshape(len(Xd), -1)
            Xd = np.nan_to_num(Xd.astype(float), nan=0.0, posinf=0.0, neginf=0.0)

            med = np.median(Xd, axis=0)
            mad = np.median(np.abs(Xd - med), axis=0) + 1e-8
            z = np.abs((Xd - med) / mad)
            raw = np.mean(np.minimum(z, 10.0), axis=1)
            o_i = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
            return o_i
        except Exception:
            return np.zeros(len(X_batch))

    def select(self, dataset, model, budget):
        X_full = np.asarray(dataset.X_train)
        X, repairable = _metadata_feature_view(dataset, "repairable_feature_indices")
        if X.shape[1] == 0:
            return np.array([], dtype=int), {"repaired_X": X_full[:0].copy()}
        diag = compute_diagnostics(
            X, dataset.y_train, model, model_X=dataset.X_train,
        )
        med = np.median(X, axis=0)
        mean = X.mean(axis=0)
        std = X.std(axis=0) + 1e-8
        z_all = np.abs((X - mean) / std)
        row_inconsistency = np.mean(np.minimum(z_all, 10.0), axis=1) / 10.0
        missing = np.mean(~np.isfinite(X), axis=1).astype(float)
        features = np.column_stack([
            diag.outlier_scores, row_inconsistency, missing,
            np.full(len(X), diag.estimated_outlier_ratio),
        ])
        heuristic = np.clip(0.6 * diag.outlier_scores + 0.4 * row_inconsistency, 0.0, 1.0)
        has_bad_cell = np.any((z_all > 3.0) | ~np.isfinite(X), axis=1)
        candidates = np.where(has_bad_cell)[0]
        idx = self._rank_with_policy(
            candidates, features[candidates], heuristic[candidates], budget,
        )
        # Eq. (8): the correction term is optimised only for candidates that are
        # actually selected for processing, so the gate starts empty each step.
        self._last_correction_batch = None
        repaired = X_full[idx].copy()
        repair_view = repaired[:, repairable]
        z = np.abs((repair_view - mean) / std)
        rows, local_cols = np.where((z > 3.0) | ~np.isfinite(repair_view))
        rows = np.asarray(rows, dtype="int64")
        local_cols = np.asarray(local_cols, dtype="int64")
        if self._corr_cfg().repair_categorical_ce and self._repair_cat_support:
            extra = self._categorical_outlier_cells(repair_view, repairable)
            if len(extra):
                merged = np.unique(
                    np.vstack([np.column_stack([rows, local_cols]), extra]), axis=0,
                )
                rows = merged[:, 0].astype("int64")
                local_cols = merged[:, 1].astype("int64")
        cols = repairable[local_cols]
        mask = np.zeros_like(repaired, dtype=bool)
        mask[rows, cols] = True
        return idx, {"repaired_X": self._correct_cells(X_full, idx, mask)}

    def stats(self):
        out = super().stats()
        out["repair_correction_loss"] = self._repair_correction_loss
        if self._repair_head is not None:
            out["repair_correction_head"] = {
                "codec": self._codec.metadata(),
                "seed": 61, "loss": "masked_mse_ce", "input_dim": self._repair_head.in_dim,
                "output_dim": self._repair_head.out_dim,
                "hidden_dims": [64, 32],
                "w3": self._repair_head.w3.tolist(), "b3": self._repair_head.b3.tolist(),
                "w1": self._repair_head.w1.tolist(), "b1": self._repair_head.b1.tolist(),
                "w2": self._repair_head.w2.tolist(), "b2": self._repair_head.b2.tolist(),
            }
        out["repair_reward_updates"] = self.correction_counts["reward_updates"]
        out["repair_categorical_columns"] = len(self._repair_cat_support)
        out["correction_head_active"] = self._repair_head is not None
        return out
