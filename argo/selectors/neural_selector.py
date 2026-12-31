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


class _CorrectionMLP:
    """Deterministic sample-conditioned correction network (CE or MSE)."""
    def __init__(self, in_dim, out_dim, seed=61, hidden=64, categorical=False):
        self.in_dim=int(in_dim); self.out_dim=int(out_dim); self.categorical=bool(categorical)
        rng=np.random.default_rng(seed)
        self.w1=rng.normal(0,np.sqrt(2/max(1,self.in_dim)),(self.in_dim,hidden)); self.b1=np.zeros(hidden)
        self.w2=rng.normal(0,np.sqrt(2/hidden),(hidden,self.out_dim)); self.b2=np.zeros(self.out_dim)
    def forward(self,x):
        x=np.asarray(x,dtype=float).reshape(-1,self.in_dim); h=np.maximum(x@self.w1+self.b1,0)
        return h,h@self.w2+self.b2
    def fit(self,x,y,epochs=20,lr=.01,weights=None):
        x=np.asarray(x,dtype=float).reshape(-1,self.in_dim); y=np.asarray(y); n=len(x)
        if not n:return 0.
        w=np.ones(n) if weights is None else np.asarray(weights,dtype=float); w=w/(w.mean()+1e-12)
        for _ in range(max(1,int(epochs))):
            h,z=self.forward(x)
            if self.categorical:
                z=z-z.max(axis=1,keepdims=True); pred=np.exp(np.clip(z,-40,40)); pred/=pred.sum(axis=1,keepdims=True)+1e-12
                dz=pred; dz[np.arange(n),y.astype(int)]-=1; dz*=w[:,None]/n
            else: dz=(z-np.asarray(y,dtype=float).reshape(n,self.out_dim))*w[:,None]/n
            gw2=h.T@dz; gb2=dz.sum(axis=0); dh=dz@self.w2.T; dh[h<=0]=0
            self.w1-=lr*(x.T@dh); self.b1-=lr*dh.sum(axis=0); self.w2-=lr*gw2; self.b2-=lr*gb2
        return float(np.mean(dz*dz))
    def update(self,x,target,lr=.01):
        self.fit(x,target,epochs=1,lr=lr)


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

        The correction head is a per-observed-class log-prior over the corrected
        label -- the closed-form cross-entropy solution of Eq. (7) on the
        Stage-I synthetic pairs, refined by the reward-gated term of Eq. (8).
        It is combined with the model evidence as a log-posterior, so the head
        genuinely participates in producing the applied label.

        Returns (logits, ok).  ok is False whenever the head is unavailable or
        its shape disagrees with the evidence; callers must then fall back to
        the plain model argmax, i.e. the pre-patch behaviour.
        """
        if self._correction_bias is None:
            return None, False
        prior_full = np.asarray(self._correction_bias, dtype="float64")
        if prior_full.ndim != 2:
            return None, False
        evidence = np.asarray(evidence, dtype="float64")
        n_cls = int(evidence.shape[1])
        if int(prior_full.shape[1]) != n_cls:
            fitted = np.full((prior_full.shape[0], n_cls),
                             -np.log(max(n_cls, 2)), dtype="float64")
            k = min(int(prior_full.shape[1]), n_cls)
            fitted[:, :k] = prior_full[:, :k]
            prior_full = fitted
        observed = np.asarray(observed, dtype="int64").clip(0, prior_full.shape[0] - 1)
        prior = prior_full[observed]
        if prior.shape != evidence.shape:
            return None, False
        blend = self._corr_cfg().correction_blend
        if self._relabel_head is not None and features is not None:
            fx=np.asarray(features,dtype=float)
            if fx.ndim==1: fx=fx[:,None]
            fx=np.clip(np.nan_to_num(fx,nan=0.0,posinf=1.0,neginf=0.0),0.0,1.0)
            if fx.shape[1]<4: fx=np.pad(fx,((0,0),(0,4-fx.shape[1])))
            _,learned=self._relabel_head.forward(fx[:,:4])
            if learned.shape==evidence.shape: prior=learned
        logits = blend * prior + np.log(np.clip(evidence, 1e-12, None))
        return logits, True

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
            n_classes = int(max(y_clean_arr.max(), y_synth_arr.max()) + 1)
            counts = np.ones((n_classes, n_classes), dtype="float32")
            for noisy_label, clean_label, weight in zip(y_synth_arr, y_clean_arr, pair_weights):
                counts[int(noisy_label), int(clean_label)] += float(weight)
            transition = counts / counts.sum(axis=1, keepdims=True)
            self._correction_bias = np.log(transition + 1e-8)
            # Match the live Relabel head's four inputs exactly: mismatch,
            # normalized observed-label loss, confidence, and ensemble disagreement.
            if shared and shared.get("proba") is not None:
                pair_proba = np.asarray(shared["proba"], dtype=float)
                pair_losses = np.asarray(shared.get("losses"), dtype=float)
                pair_disagreement = np.asarray(
                    shared.get("disagreement", np.zeros(n, dtype=float)), dtype=float
                )
            else:
                pair_proba = np.asarray(model.predict_proba(X_flat), dtype=float)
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
            self._relabel_head = _CorrectionMLP(4, n_classes, seed=61, categorical=True)
            self._relabel_head.fit(relabel_x,y_clean_arr,epochs=max(20,int(epochs)*8),
                                   lr=max(.005,min(.03,float(lr)*6)),weights=pair_weights)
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
        if self._correction_bias is not None and getattr(feedback, "corrected_labels", None):
            for index, clean_label in feedback.corrected_labels.items():
                if 0 <= int(index) < len(dataset.y_train):
                    observed = int(dataset.y_train[int(index)])
                    self._correction_bias[observed] *= 0.99
                    self._correction_bias[observed, int(clean_label)] += self._policy_lr

    def update_with_reward(self, reward, accepted=True):
        self.last_reward_update = float(reward)
        batch = self._last_policy_batch
        if batch is None:
            return
        advantage = float(reward) - self._reward_baseline
        self._reward_baseline = 0.9 * self._reward_baseline + 0.1 * float(reward)
        self._selection_head.reward(batch["features"], batch["decisions"], advantage, lr=self._policy_lr)
        corr = self._last_correction_batch
        if corr is not None and self._correction_bias is not None:
            for observed, chosen, probability in zip(corr["observed"], corr["chosen"], corr["probabilities"]):
                grad = -np.asarray(probability, dtype="float32")
                grad[int(chosen)] += 1.0
                self._correction_bias[int(observed)] += self._policy_lr * advantage * grad
            if self._relabel_head is not None and "features" in corr:
                self._relabel_head.update(corr["features"],np.asarray(corr["chosen"],dtype=int),
                                          lr=self._policy_lr*max(0.0,advantage))

    def stats(self):
        base = {
            "last_loss": self.last_loss,
            "last_feedback_loss": self.last_feedback_loss,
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
                and self._correction_bias is not None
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
        corr_logits, corr_ok = (
            self._relabel_correction_logits(observed, evidence, features[idx])
            if (len(idx) and self._corr_cfg().relabel_correction_head)
            else (None, False)
        )
        if corr_ok:
            # pi_corr produces the applied correction; its own distribution is
            # what Eq. (8) differentiates, so cache that rather than the raw
            # model evidence.
            correction_proba = self._softmax_rows(corr_logits)
            new_labels = correction_proba.argmax(axis=1)
        else:
            correction_proba = evidence
            new_labels = pred[idx]
        self._last_correction_batch = {
            "observed": observed.copy(), "chosen": new_labels.copy(),
            "probabilities": correction_proba.copy(),
            "features": np.clip(np.nan_to_num(features[idx],nan=0.0,posinf=1.0,neginf=0.0),0.0,1.0),
        } if len(idx) else None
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
        self._repair_coef = None
        self._repair_head = None
        self._repair_reward_mix = 1.0
        self._repair_intercept = None
        self._repair_correction_loss = None
        # Stage-I replay buffer and median fallback map, retained so Eq. (7)
        # can keep supervising the correction head when Eq. (8) rewards arrive.
        self._repair_replay_x = None
        self._repair_replay_y = None
        self._repair_median = None
        self._repair_cat_map = None
        self._repair_cat_support = None
        self._repair_reward_updates = 0
        self._repair_shrink_steps = 0

    def warmup_with_pairs(self, pairs, X_all, y_all, model, epochs=2,
                          batch_size=64, lr=0.001, verbose=False):
        result = super().warmup_with_pairs(
            pairs, X_all, y_all, model, epochs=epochs,
            batch_size=batch_size, lr=lr, verbose=verbose,
        )
        repair_pairs = [
            pair for pair in pairs
            if pair.noise_type in {"feature_corrupt", "outlier"}
            and getattr(pair, "x_clean", None) is not None
        ]
        if repair_pairs:
            corrupted = np.asarray([np.asarray(p.x).reshape(-1) for p in repair_pairs], dtype=float)
            clean = np.asarray([np.asarray(p.x_clean).reshape(-1) for p in repair_pairs], dtype=float)
            corrupted = np.nan_to_num(corrupted, nan=0.0, posinf=0.0, neginf=0.0)
            clean = np.nan_to_num(clean, nan=0.0, posinf=0.0, neginf=0.0)
            x_mean, y_mean = corrupted.mean(axis=0), clean.mean(axis=0)
            covariance = np.mean((corrupted - x_mean) * (clean - y_mean), axis=0)
            variance = np.mean((corrupted - x_mean) ** 2, axis=0) + 1e-6
            self._repair_coef = np.clip(covariance / variance, 0.0, 2.0)
            if corrupted.shape[1] == clean.shape[1]:
                self._repair_head = _CorrectionMLP(corrupted.shape[1], clean.shape[1], seed=61)
                self._repair_head.fit(corrupted,clean,epochs=30,lr=.01)
            self._repair_intercept = y_mean - self._repair_coef * x_mean
            predicted = corrupted * self._repair_coef + self._repair_intercept
            if self._repair_head is not None:
                _, predicted = self._repair_head.forward(corrupted)
            self._repair_correction_loss = float(np.mean((predicted - clean) ** 2))
            keep = min(len(corrupted), 4096)
            self._repair_replay_x = np.array(corrupted[:keep], dtype="float64", copy=True)
            self._repair_replay_y = np.array(clean[:keep], dtype="float64", copy=True)
            self._repair_median = np.median(self._repair_replay_y, axis=0)
            result["correction_loss"] = self._repair_correction_loss
            if self._corr_cfg().repair_categorical_ce:
                self._repair_cat_map, cat_idx = self._fit_categorical_correction(
                    corrupted, clean,
                )
                result["categorical_correction_columns"] = int(len(cat_idx))
        return result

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

    def _fit_categorical_correction(self, corrupted, clean):
        """Eq. (7) instantiated with cross-entropy for categorical attributes.

        The CE-optimal categorical predictor is the empirical conditional
        P(clean level | corrupted level), so this is the closed-form solution
        of Lcorr rather than an approximation of it.
        """
        cat_idx = self._infer_categorical_columns(clean)
        mapping = {}
        support = {}
        for j in cat_idx:
            src = np.round(np.nan_to_num(corrupted[:, j])).astype("int64")
            dst = np.round(np.nan_to_num(clean[:, j])).astype("int64")
            fallback = int(np.bincount(np.clip(dst, 0, None)).argmax()) if dst.size else 0
            table = {}
            for s, d in zip(src, dst):
                bucket = table.setdefault(int(s), {})
                bucket[int(d)] = bucket.get(int(d), 0) + 1
            resolved = {s: max(c.items(), key=lambda kv: kv[1])[0] for s, c in table.items()}
            mapping[int(j)] = (resolved, fallback)
            support[int(j)] = {int(v) for v in np.unique(dst)}
        self._repair_cat_support = support
        return mapping, cat_idx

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
        if not self._repair_cat_map or not support:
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

    def _apply_categorical_correction(self, source, predicted, rows, cols):
        """Overwrite the categorical cells with the Eq. (7) CE head's output."""
        out = predicted
        for row, col in zip(rows, cols):
            entry = self._repair_cat_map.get(int(col))
            if entry is None:
                continue
            resolved, fallback = entry
            key = int(np.round(float(np.nan_to_num(source[row, col]))))
            out[row, col] = float(resolved.get(key, fallback))
        return out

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
        if self._corr_cfg().repair_categorical_ce and self._repair_cat_map:
            extra = self._categorical_outlier_cells(repair_view, repairable)
            if len(extra):
                merged = np.unique(
                    np.vstack([np.column_stack([rows, local_cols]), extra]), axis=0,
                )
                rows = merged[:, 0].astype("int64")
                local_cols = merged[:, 1].astype("int64")
        cols = repairable[local_cols]
        if len(rows) > 0:
            if self._repair_coef is not None and self._repair_coef.size == X_full.shape[1]:
                safe = repaired.copy()
                bad_rows, bad_cols = np.where(~np.isfinite(safe))
                if len(bad_rows):
                    local_lookup = {int(c): i for i, c in enumerate(repairable)}
                    for bad_row, bad_col in zip(bad_rows, bad_cols):
                        if int(bad_col) in local_lookup:
                            safe[bad_row, bad_col] = med[local_lookup[int(bad_col)]]
                        else:
                            safe[bad_row, bad_col] = 0.0
                predicted = safe * self._repair_coef + self._repair_intercept
                if self._repair_head is not None and safe.shape[1] == self._repair_head.in_dim:
                    _, neural_pred = self._repair_head.forward(safe)
                    predicted = ((1.0-self._repair_reward_mix)*predicted
                                 + self._repair_reward_mix*neural_pred)
                low = np.nanquantile(X_full, 0.01, axis=0)
                high = np.nanquantile(X_full, 0.99, axis=0)
                predicted = np.clip(predicted, low, high)
                if self._corr_cfg().repair_categorical_ce and self._repair_cat_map:
                    predicted = self._apply_categorical_correction(
                        safe, predicted, rows, cols,
                    )
                repaired[rows, cols] = predicted[rows, cols]
                if self._corr_cfg().repair_reward_updates:
                    # Eq. (8) gate.  Only cached when the reward update is on:
                    # the pre-patch selector never cached repair cells, so the
                    # OFF path stays identical in internal state too.
                    self._last_correction_batch = {
                        "rows": rows.copy(), "cols": cols.copy(),
                        "inputs": safe[rows, cols].copy(),
                        "predicted": predicted[rows, cols].copy(),
                        "fallback": np.asarray(med, dtype="float64")[local_cols].copy(),
                    }
            else:
                repaired[rows, cols] = med[local_cols]
        return idx, {"repaired_X": repaired}

    def update_with_reward(self, reward, accepted=True):
        """Eq. (8) second term for o_t = rp (feature repair).

        The pre-patch code froze the repair head after Stage I, so the
        reward-gated correction policy gradient never reached it.  v_hat is a
        continuous vector here, so Lcorr is the MSE instantiation of Eq. (7):
        a positive advantage means the repairs helped and the head takes
        gradient steps toward its Stage-I supervised optimum, while a negative
        advantage means they hurt and the head shrinks back toward the safe
        median-imputation map.
        """
        # Read the advantage against the same baseline the selection head uses,
        # i.e. before super() moves the running average.
        advantage = float(reward) - float(self._reward_baseline)
        super().update_with_reward(reward, accepted=accepted)
        if not self._corr_cfg().repair_reward_updates:
            return
        if self._repair_coef is None or self._repair_replay_x is None:
            return
        if advantage == 0.0:
            return
        if self._repair_head is not None:
            if advantage > 0:
                self._repair_head.fit(self._repair_replay_x,self._repair_replay_y,
                    epochs=1,lr=min(.02,self._policy_lr*abs(advantage)))
                self._repair_reward_mix=min(1.0,self._repair_reward_mix+.02*abs(advantage))
            else:
                self._repair_reward_mix=max(0.0,self._repair_reward_mix-.05*abs(advantage))
        lr = float(self._policy_lr)
        coef = np.array(self._repair_coef, dtype="float64", copy=True)
        intercept = np.array(self._repair_intercept, dtype="float64", copy=True)
        x = self._repair_replay_x
        y = self._repair_replay_y
        if advantage > 0.0:
            # Lcorr is exactly quadratic in (coef, intercept) and separable
            # per column, so take a damped diagonal-Newton step.  alpha <= 1
            # cannot overshoot; a raw lr-scaled gradient on the unstandardised
            # replay features can, and was measured ascending Lcorr.
            alpha = float(np.clip(lr * 50.0 * abs(advantage), 0.0, 1.0))
            denom = np.maximum(np.mean(x * x, axis=0), 1e-12)
            for _ in range(3):
                residual = x * coef + intercept - y          # d Lcorr / d v_hat
                coef -= alpha * np.mean(residual * x, axis=0) / denom
                intercept -= alpha * float(np.mean(residual))
            self._repair_reward_updates += 1
        else:
            shrink = min(0.25, lr * abs(advantage))
            target = (self._repair_median if self._repair_median is not None
                      else intercept)
            coef = coef * (1.0 - shrink)
            intercept = intercept * (1.0 - shrink) + np.asarray(target, dtype="float64") * shrink
            self._repair_shrink_steps += 1
        self._repair_coef = np.clip(coef, 0.0, 2.0)
        self._repair_intercept = intercept
        pred = x * self._repair_coef + self._repair_intercept
        self._repair_correction_loss = float(np.mean((pred - y) ** 2))

    def stats(self):
        out = super().stats()
        out["repair_correction_loss"] = self._repair_correction_loss
        out["repair_correction_mix"] = float(self._repair_reward_mix)
        if self._repair_head is not None:
            out["repair_correction_head"] = {
                "seed": 61, "loss": "mse", "input_dim": self._repair_head.in_dim,
                "output_dim": self._repair_head.out_dim,
                "w1": self._repair_head.w1.tolist(), "b1": self._repair_head.b1.tolist(),
                "w2": self._repair_head.w2.tolist(), "b2": self._repair_head.b2.tolist(),
            }
        out["repair_reward_updates"] = self._repair_reward_updates
        out["repair_shrink_steps"] = self._repair_shrink_steps
        out["repair_categorical_columns"] = (
            0 if not self._repair_cat_map else len(self._repair_cat_map)
        )
        out["correction_head_active"] = bool(
            self._corr_cfg().repair_reward_updates
            or self._corr_cfg().repair_categorical_ce
        )
        return out
