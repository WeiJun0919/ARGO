#!/usr/bin/env python3
"""Exp-1: train ARGO on nested train subsets and transfer it to full train.

The prepared train/validation/test splits are never recreated.  Percentages
only select nested rows inside the already prepared training split.  A source
checkpoint is trained once per (dataset, seed, percentage) and is reused by
the frozen and fine-tune target runs.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import pickle
import random
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = PROJECT / "outputs" / "exp1_subsec_to_full"
OFFICIAL_ROOT = Path("/home/extra_home/weijun/official_datasets_20261029")


def json_dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sync_cuda():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def set_seed(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))
    try:
        import torch
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
    except Exception:
        pass


def runner_args(cli):
    """Use the baseline parser so defaults cannot silently drift."""
    import run_paper_reproduction as runner
    old = sys.argv[:]
    try:
        sys.argv = ["run_paper_reproduction.py"] + list(cli)
        return runner.parse_args()
    finally:
        sys.argv = old


def build_args(config, dataset, seed, output_root):
    cli = [
        "--dataset", dataset,
        "--noise-rate", str(config.noise_rate),
        "--seed", str(seed),
        "--model-seed", str(seed),
        "--output-root", str(output_root),
        "--warmup-epochs", str(config.warmup_epochs),
        "--stage2-steps-per-action", str(config.stage2_steps_per_action),
        "--stage3-steps", str(config.stage3_steps),
        "--budget-ratio", str(config.budget_ratio),
        "--lambda-noise-reduction", str(config.lambda_noise_reduction),
        "--tabular-epochs", str(config.cleaning_tabular_epochs),
        "--tabular-batch-size", str(config.batch_size),
        "--tabular-lr", str(config.learning_rate),
        "--image-epochs", str(config.cleaning_image_epochs),
        "--image-batch-size", str(config.image_batch_size),
        "--image-backbone", config.image_backbone,
        "--device", config.device,
        "--save-dataset-artifacts",
    ]
    cli.append("--stage3-early-stop" if config.stage3_early_stop else "--no-stage3-early-stop")
    cli.append("--use-proxy-reward" if config.use_proxy_reward else "--no-use-proxy-reward")
    cli.append("--use-differential-training" if config.use_differential_training else "--no-use-differential-training")
    return runner_args(cli)


def load_full_bundle(dataset, seed, noise_rate):
    """Load one existing prepared split without making a new split."""
    if dataset == "movie":
        from run_movie_table5_mlp import build_movie_bundle
        return build_movie_bundle("movie", noise_rate=noise_rate, random_state=seed)
    from argo.data.paper_registry import build_paper_bundle
    return build_paper_bundle(
        dataset,
        noise_rate=noise_rate,
        random_state=seed,
        strict_protocol=True,
        native_features=True,
    )


def nested_indices(labels, seed, percentages=(20, 40, 60, 80, 100)):
    """Deterministic class-stratified nested indices within an existing train."""
    labels = np.asarray(labels)
    by_class = {}
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        rng = np.random.default_rng(int(seed) * 1009 + int(label) * 9176 + 13)
        by_class[int(label)] = rows[rng.permutation(len(rows))]
    result = {}
    for percentage in sorted(set(map(int, percentages))):
        selected = []
        for rows in by_class.values():
            count = len(rows) if percentage == 100 else max(1, int(math.floor(len(rows) * percentage / 100.0)))
            selected.extend(rows[:count].tolist())
        result[percentage] = np.asarray(sorted(selected), dtype=np.int64)
    for left, right in zip(sorted(result), sorted(result)[1:]):
        if not set(result[left]).issubset(set(result[right])):
            raise RuntimeError("nested subset construction failed")
    return result


TRAIN_ALIGNED_FIELDS = (
    "X_train", "y_train", "sample_ids_train", "noise_types_train",
    "noise_remaining_train", "noise_target_y_train", "noise_feature_mask_train",
    "noise_reference_X_train", "X_train_clean", "y_train_clean",
    "protected_clean_mask",
)


def take_rows(value, indices):
    if value is None:
        return None
    try:
        return value[indices]
    except Exception:
        array = np.asarray(value)
        return array[indices]


def subset_dataset(full_dataset, indices, percentage):
    dataset = full_dataset.copy()
    full_n = len(full_dataset.y_train)
    for name in TRAIN_ALIGNED_FIELDS:
        value = getattr(dataset, name, None)
        if value is None:
            continue
        try:
            if len(value) == full_n:
                setattr(dataset, name, take_rows(value, indices))
        except TypeError:
            pass
    metadata = copy.deepcopy(getattr(dataset, "metadata", None) or {})
    metadata["exp1_source_percentage"] = int(percentage)
    metadata["exp1_full_train_rows"] = int(full_n)
    metadata["exp1_source_train_rows"] = int(len(indices))
    metadata["exp1_full_train_indices"] = np.asarray(indices, dtype=np.int64).tolist()
    dataset.metadata = metadata
    return dataset


def subset_manifest(bundle, seed, mapping):
    y = np.asarray(bundle.dataset.y_train)
    sample_ids = getattr(bundle.dataset, "sample_ids_train", None)
    rows = {}
    for percentage, indices in mapping.items():
        counts = np.bincount(y[indices], minlength=int(y.max()) + 1)
        rows[str(percentage)] = {
            "row_count": int(len(indices)),
            "class_counts": counts.astype(int).tolist(),
            "train_indices": indices.astype(int).tolist(),
            "source_row_ids": (
                None if sample_ids is None
                else np.asarray(sample_ids)[indices].astype(int).tolist()
            ),
        }
    return {
        "policy": "nested class-stratified subsets inside the existing prepared train; validation/test unchanged",
        "seed": int(seed),
        "full_train_rows": int(len(y)),
        "validation_rows": int(len(bundle.dataset.y_val)),
        "test_rows": int(len(bundle.dataset.y_test)),
        "subsets": rows,
        "data_audit": bundle.audit,
    }


def make_trainer(args, dataset, artifact_dir):
    import run_paper_reproduction as runner
    from argo.governance.trainer import ARGOTrainer
    from argo.models.state_encoder import StateEncoder
    from argo.rl.env import ARGOEnv
    from argo.rl.ppo_agent import PPOAgent
    from argo.selectors.modality_aware_selectors import build_selectors_for_dataset
    from argo.selectors.neural_selector import set_selector_correction_config

    set_selector_correction_config(
        relabel_correction_head=True,
        repair_reward_updates=True,
        repair_categorical_ce=True,
        correction_blend=1.0,
    )
    actions, selectors, _ = build_selectors_for_dataset(dataset)
    model, family = runner.build_downstream(args, dataset)
    encoder = StateEncoder(
        action_dim=len(actions), history_len=5,
        max_steps=args.stage2_steps_per_action * max(1, len(actions) - 1) + args.stage3_steps,
    )
    agent = PPOAgent(actions, state_encoder=encoder, device="cpu", random_state=args.model_seed)
    env = ARGOEnv(
        dataset, model, encoder, selectors,
        budget_ratio=args.budget_ratio,
        rollback_on_negative=args.rollback_on_negative,
        use_differential_training=args.use_differential_training,
        diff_mode="replace",
        exact_eval_interval=args.exact_eval_interval,
        full_retrain_modified_ratio=args.full_retrain_modified_ratio,
        transactional_commits=args.safe_governance,
        commit_min_gain=0.0,
        lambda_noise_reduction=args.lambda_noise_reduction,
    )
    proxy = None
    if args.use_proxy_reward:
        from argo.governance.proxy_reward import ProxyRewardTrainer
        proxy = ProxyRewardTrainer(
            state_dim=encoder.state_dim(dataset, model),
            action_dim=len(actions), action_names=actions, device="cpu",
        )
    modality = str(getattr(dataset, "modality", "tabular") or "tabular").lower()
    governance_epochs = args.image_epochs if modality == "image" else args.tabular_epochs
    trainer = ARGOTrainer(
        env, agent,
        save_best_csv=None,
        save_best_dataset=str(Path(artifact_dir) / "best_cleaned_dataset.pkl"),
        proxy_reward_trainer=proxy,
        stage1_selection=args.stage1_selection,
        stage1_classifier_epochs=args.stage1_classifier_epochs,
        stage1_downstream_epoch_ratio=args.stage1_downstream_epoch_ratio,
        stage1_governance_epochs=governance_epochs,
        stage3_early_stop=args.stage3_early_stop,
        stage3_probe_interval=args.stage3_probe_interval,
        stage3_min_val_gain=args.stage3_min_val_gain,
        stage3_low_gain_patience=args.stage3_low_gain_patience,
        stage3_min_steps=args.stage3_min_steps,
        stage3_early_stop_probe_mode=args.stage3_early_stop_probe,
    )
    return trainer, family


def timed(callable_):
    sync_cuda()
    started = time.perf_counter()
    value = callable_()
    sync_cuda()
    return value, time.perf_counter() - started


def policy_digest(agent):
    if agent.model is None:
        return None
    digest = hashlib.sha256()
    for name, value in sorted(agent.model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def selector_parameter_digest(selectors):
    """Hash learned low-level parameters while ignoring transient row caches."""
    digest = hashlib.sha256()
    learned_names = (
        "_selection_head", "_relabel_head", "_correction_bias", "_policy_weights",
        "_policy_bias", "_warmup_scale", "_warmup_bias", "_reward_baseline",
    )
    for selector_name, selector in sorted(selectors.items()):
        digest.update(selector_name.encode("utf-8"))
        for attr_name in learned_names:
            value = getattr(selector, attr_name, None)
            digest.update(attr_name.encode("utf-8"))
            if value is None:
                digest.update(b"<none>")
            elif isinstance(value, (float, int, bool, str)):
                digest.update(repr(value).encode("utf-8"))
            elif isinstance(value, np.ndarray):
                digest.update(value.tobytes())
            else:
                for field in ("w1", "b1", "w2", "b2"):
                    array = getattr(value, field, None)
                    if array is not None:
                        digest.update(field.encode("utf-8"))
                        digest.update(np.asarray(array).tobytes())
    return digest.hexdigest()


def save_transfer_checkpoint(trainer, directory, metadata):
    import torch
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = trainer.env.get_state()
    trainer.agent._ensure_model(state)
    policy_path = directory / "policy_checkpoint.pt"
    torch.save({
        "action_names": list(trainer.agent.action_names),
        "model_state": trainer.agent.model.state_dict(),
        "optimizer_state": trainer.agent.optimizer.state_dict(),
        "rng_state": trainer.agent.rng.bit_generator.state,
        "update_count": int(trainer.agent.update_count),
        "state_dim": int(np.asarray(state).size),
        "policy_sha256": policy_digest(trainer.agent),
    }, policy_path)
    selector_path = directory / "selector_checkpoint.pkl"
    transient = {"ilde_result", "_last_policy_batch", "_last_correction_batch", "_clean_indices"}
    selector_state = {
        name: {
            key: copy.deepcopy(value)
            for key, value in selector.__dict__.items()
            if key not in transient
        }
        for name, selector in trainer.env.selectors.items()
    }
    with selector_path.open("wb") as handle:
        pickle.dump(selector_state, handle, protocol=pickle.HIGHEST_PROTOCOL)
    manifest = dict(metadata)
    manifest.update({
        "policy_checkpoint": str(policy_path),
        "policy_file_sha256": file_sha256(policy_path),
        "selector_checkpoint": str(selector_path),
        "selector_file_sha256": file_sha256(selector_path),
        "policy_parameter_sha256": policy_digest(trainer.agent),
        "selector_parameter_sha256": selector_parameter_digest(trainer.env.selectors),
        "actions": list(trainer.agent.action_names),
    })
    json_dump(directory / "checkpoint_manifest.json", manifest)
    return manifest


def load_transfer_checkpoint(trainer, directory):
    import torch
    directory = Path(directory)
    checkpoint = torch.load(directory / "policy_checkpoint.pt", map_location="cpu")
    if list(checkpoint["action_names"]) != list(trainer.agent.action_names):
        raise ValueError("source and target action order differs")
    state = trainer.env.get_state()
    if int(np.asarray(state).size) != int(checkpoint["state_dim"]):
        raise ValueError("source and target policy state dimensions differ")
    trainer.agent._ensure_model(state)
    trainer.agent.model.load_state_dict(checkpoint["model_state"])
    trainer.agent.optimizer.load_state_dict(checkpoint["optimizer_state"])
    trainer.agent.rng.bit_generator.state = checkpoint["rng_state"]
    trainer.agent.update_count = int(checkpoint["update_count"])
    with (directory / "selector_checkpoint.pkl").open("rb") as handle:
        selector_state = pickle.load(handle)
    if set(selector_state) != set(trainer.env.selectors):
        raise ValueError("source and target selector sets differ")
    for name, state_dict in selector_state.items():
        trainer.env.selectors[name].__dict__.update(copy.deepcopy(state_dict))
    return checkpoint


def detect_full_without_warmup(trainer, epochs):
    from argo.data.augmentation_pool import maybe_build_generated_aug_pool
    from argo.selectors.ide_module import run_stage1_ilde_detection
    cache = run_stage1_ilde_detection(
        dataset=trainer.env.dataset,
        model=trainer.env.model,
        clean_y_train=None,
        epochs=int(epochs),
        verbose=False,
        modality=getattr(trainer.env.dataset, "modality", None),
    )
    clean_indices = cache.get("_final_clean_indices")
    for selector in trainer.env.selectors.values():
        selector._clean_indices = clean_indices
    if clean_indices is not None and trainer.env._use_diff:
        trainer.env.enable_differential(clean_indices)
    maybe_build_generated_aug_pool(trainer.env.dataset, trainer.env.model, cache)
    return {
        "clean_indices": int(0 if clean_indices is None else len(clean_indices)),
        "cache_keys": sorted(str(key) for key in cache if not str(key).startswith("_")),
    }


def freeze_policy_and_selectors(trainer):
    """Disable all source-policy updates while keeping deterministic inference."""
    agent = trainer.agent
    original_select = agent.select_action
    agent.select_action = lambda state, deterministic=False: original_select(state, deterministic=True)
    agent.record_transition = lambda *args, **kwargs: None
    agent.update_policy = lambda *args, **kwargs: agent.last_losses
    agent.training_enabled = False
    if agent.model is not None:
        agent.model.eval()
        for parameter in agent.model.parameters():
            parameter.requires_grad_(False)
    for selector in trainer.env.selectors.values():
        selector.update_with_reward = lambda *args, **kwargs: None
        selector.update_with_feedback = lambda *args, **kwargs: None


def log_rows(logs):
    fields = (
        "action_name", "reward", "old_score", "new_score", "n_processed",
        "used_proxy", "exact_evaluation", "reverted", "full_retrain_seconds",
        "noise_count_before", "noise_count_after", "noise_reduction_ratio",
    )
    rows = []
    for step, log in enumerate(logs, start=1):
        row = {"step": step}
        for field in fields:
            value = getattr(log, field, None)
            if isinstance(value, np.generic):
                value = value.item()
            row[field] = value
        rows.append(row)
    return rows


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_cleaned_outputs(dataset, directory, metadata):
    from argo.data.io_utils import save_dataset_artifact
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory / "final_cleaned_dataset.pkl"
    save_dataset_artifact(dataset, artifact, metadata=metadata)
    X = dataset.X_train
    y = np.asarray(dataset.y_train)
    ids = getattr(dataset, "sample_ids_train", None)
    modality = str(getattr(dataset, "modality", "tabular") or "tabular").lower()
    if modality == "tabular" and len(X.shape) == 2:
        import pandas as pd
        values = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        names = list(getattr(dataset, "feature_names", None) or [])
        if len(names) != values.shape[1]:
            names = ["feature_%06d" % i for i in range(values.shape[1])]
        frame = pd.DataFrame(values, columns=names)
        if ids is not None:
            frame.insert(0, "source_row_id", np.asarray(ids))
        frame["label"] = y
        frame.to_csv(directory / "cleaned_train.csv", index=False)
    else:
        np.savez_compressed(
            directory / "cleaned_train_index_labels.npz",
            source_row_id=(np.arange(len(y)) if ids is None else np.asarray(ids)),
            label=y,
        )
    return artifact


class MLP20:
    """Batched dense/sparse/image MLP; never densifies the complete text matrix."""
    def __init__(self, seed, epochs=20, hidden=(128, 64), batch_size=256,
                 lr=1e-3, weight_decay=1e-4, device="auto"):
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.hidden = tuple(map(int, hidden))
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.device_request = device
        self.model = None
        self.mean = None
        self.scale = None

    @staticmethod
    def _flat_width(X):
        return int(np.prod(X.shape[1:]))

    @staticmethod
    def _batch(X, indices):
        values = X[indices]
        if hasattr(values, "toarray"):
            values = values.toarray()
        values = np.asarray(values, dtype=np.float32)
        return values.reshape(len(indices), -1)

    def _moments(self, X):
        try:
            from scipy.sparse import issparse
            if issparse(X):
                mean = np.asarray(X.mean(axis=0)).ravel().astype(np.float32)
                second = np.asarray(X.multiply(X).mean(axis=0)).ravel().astype(np.float32)
                scale = np.sqrt(np.maximum(second - mean * mean, 1e-12)).astype(np.float32)
                scale[scale < 1e-6] = 1.0
                return mean, scale
        except Exception:
            pass
        width = self._flat_width(X)
        total = np.zeros(width, dtype=np.float64)
        total2 = np.zeros(width, dtype=np.float64)
        count = 0
        for start in range(0, len(X), self.batch_size):
            idx = np.arange(start, min(start + self.batch_size, len(X)))
            batch = self._batch(X, idx).astype(np.float64)
            total += batch.sum(axis=0)
            total2 += (batch * batch).sum(axis=0)
            count += len(batch)
        mean = (total / max(count, 1)).astype(np.float32)
        scale = np.sqrt(np.maximum(total2 / max(count, 1) - mean.astype(np.float64) ** 2, 1e-12)).astype(np.float32)
        scale[scale < 1e-6] = 1.0
        return mean, scale

    def fit(self, X, y, n_classes):
        import torch
        import torch.nn as nn
        set_seed(self.seed)
        requested = str(self.device_request).lower()
        if requested == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(requested)
        self.mean, self.scale = self._moments(X)
        widths = [self._flat_width(X)] + list(self.hidden) + [int(n_classes)]
        layers = []
        for left, right in zip(widths[:-2], widths[1:-1]):
            layers.extend([nn.Linear(left, right), nn.ReLU(), nn.LayerNorm(right), nn.Dropout(0.15)])
        layers.append(nn.Linear(widths[-2], widths[-1]))
        self.model = nn.Sequential(*layers).to(device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.CrossEntropyLoss()
        labels = np.asarray(y, dtype=np.int64)
        rng = np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            order = rng.permutation(len(labels))
            self.model.train()
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                xb = (self._batch(X, idx) - self.mean) / self.scale
                xb = torch.from_numpy(np.ascontiguousarray(xb)).to(device)
                yb = torch.from_numpy(labels[idx]).to(device)
                optimizer.zero_grad(set_to_none=True)
                criterion(self.model(xb), yb).backward()
                optimizer.step()
        self.device = device
        return self

    def score(self, X, y):
        import torch
        labels = np.asarray(y, dtype=np.int64)
        correct = 0
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(labels), self.batch_size):
                idx = np.arange(start, min(start + self.batch_size, len(labels)))
                xb = (self._batch(X, idx) - self.mean) / self.scale
                pred = self.model(torch.from_numpy(np.ascontiguousarray(xb)).to(self.device)).argmax(1).cpu().numpy()
                correct += int((pred == labels[idx]).sum())
        return correct / max(1, len(labels))


def evaluate_mlp20(dataset, sealed_test, seed, config):
    X_test, y_test = sealed_test
    n_classes = len(getattr(dataset, "class_names", None) or [])
    if n_classes <= 0:
        n_classes = int(max(np.max(dataset.y_train), np.max(dataset.y_val)) + 1)
    model = MLP20(
        seed=seed, epochs=20, hidden=(128, 64), batch_size=config.batch_size,
        lr=config.learning_rate, weight_decay=1e-4, device=config.device,
    )
    sync_cuda()
    started = time.perf_counter()
    model.fit(dataset.X_train, dataset.y_train, n_classes=n_classes)
    sync_cuda()
    fit_seconds = time.perf_counter() - started
    return {
        "accuracy": float(model.score(X_test, y_test)),
        "validation_accuracy": float(model.score(dataset.X_val, dataset.y_val)),
        "final_mlp_fit_seconds_excluded": float(fit_seconds),
        "epochs": 20,
        "hidden_dims": [128, 64],
        "batch_size": int(config.batch_size),
        "learning_rate": float(config.learning_rate),
        "test_rows": int(len(y_test)),
    }


def train_source(config, args, full_bundle, indices, percentage, source_dir):
    source_dir = Path(source_dir)
    source_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.model_seed)
    source_dataset = subset_dataset(full_bundle.dataset, indices, percentage)
    source_dataset.X_test = None
    source_dataset.y_test = None
    trainer, family = make_trainer(args, source_dataset, source_dir)
    stage1, t1 = timed(lambda: trainer.warmup_selectors(epochs=args.warmup_epochs))
    stage2, t2 = timed(lambda: trainer.refine_selectors_fixed_policy(args.stage2_steps_per_action))
    stage3, t3 = timed(lambda: trainer.joint_train(args.stage3_steps))
    trainer.restore_best()
    timing = {
        "stage1_seconds_including_error_detection": float(t1),
        "stage2_seconds": float(t2),
        "stage3_seconds": float(t3),
        "stage1_stage3_seconds": float(t1 + t2 + t3),
        "final_mlp_training_included": False,
    }
    json_dump(source_dir / "timing.json", timing)
    checkpoint = save_transfer_checkpoint(trainer, source_dir, {
        "dataset": config._active_dataset,
        "seed": int(args.seed),
        "percentage": int(percentage),
        "train_rows": int(len(indices)),
        "downstream_family_during_cleaning": family,
        "timing": timing,
    })
    json_dump(source_dir / "stage_summary.json", {
        "stage1": stage1,
        "stage2_steps": len(stage2),
        "stage3_steps": len(stage3),
        "timing": timing,
        "checkpoint": checkpoint,
    })
    return trainer, timing


def run_transfer(config, args, full_bundle, checkpoint_dir, strategy, target_dir, source_timing):
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.model_seed)
    target_dataset = full_bundle.dataset.copy()
    sealed = (target_dataset.X_test, np.asarray(target_dataset.y_test).copy())
    target_dataset.X_test = None
    target_dataset.y_test = None
    trainer, family = make_trainer(args, target_dataset, target_dir)
    load_transfer_checkpoint(trainer, checkpoint_dir)
    before_digest = policy_digest(trainer.agent)
    selector_before_digest = selector_parameter_digest(trainer.env.selectors)
    detection, detection_seconds = timed(lambda: detect_full_without_warmup(trainer, args.warmup_epochs))
    if strategy == "frozen":
        freeze_policy_and_selectors(trainer)
    logs, stage3_seconds = timed(lambda: trainer.joint_train(args.stage3_steps))
    trainer.restore_best()
    after_digest = policy_digest(trainer.agent)
    selector_after_digest = selector_parameter_digest(trainer.env.selectors)
    if strategy == "frozen" and before_digest != after_digest:
        raise RuntimeError("Frozen transfer changed PPO parameters")
    if strategy == "frozen" and selector_before_digest != selector_after_digest:
        raise RuntimeError("Frozen transfer changed selector parameters")
    transfer_seconds = detection_seconds + stage3_seconds
    total_seconds = float(source_timing["stage1_stage3_seconds"] + transfer_seconds)
    artifact = save_cleaned_outputs(trainer.env.dataset, target_dir, {
        "artifact_type": "exp1_full_train_cleaned",
        "strategy": strategy,
        "source_checkpoint": str(checkpoint_dir),
    })
    evaluation = evaluate_mlp20(trainer.env.dataset, sealed, args.seed, config)
    write_csv(target_dir / "stage3_operations.csv", log_rows(logs))
    result = {
        "dataset": config._active_dataset,
        "seed": int(args.seed),
        "training_percentage": int(config._active_percentage),
        "strategy": strategy,
        "accuracy": evaluation["accuracy"],
        "validation_accuracy": evaluation["validation_accuracy"],
        "training_seconds": float(source_timing["stage1_stage3_seconds"]),
        "transfer_detection_seconds": float(detection_seconds),
        "transfer_stage3_seconds": float(stage3_seconds),
        "transfer_seconds": float(transfer_seconds),
        "total_seconds": total_seconds,
        "final_mlp_fit_seconds_excluded": evaluation["final_mlp_fit_seconds_excluded"],
        "cleaned_dataset": str(artifact),
        "policy_parameter_sha256_before": before_digest,
        "policy_parameter_sha256_after": after_digest,
        "selector_parameter_sha256_before": selector_before_digest,
        "selector_parameter_sha256_after": selector_after_digest,
        "frozen_policy_unchanged": bool(strategy != "frozen" or before_digest == after_digest),
        "frozen_selectors_unchanged": bool(
            strategy != "frozen" or selector_before_digest == selector_after_digest
        ),
        "target_detection": detection,
        "target_stage3_steps": int(len(logs)),
        "cleaning_downstream_family": family,
        "final_evaluator": evaluation,
    }
    json_dump(target_dir / "result.json", result)
    return result


def run_full_baseline(config, args, full_bundle, full_dir):
    full_dir = Path(full_dir)
    full_dir.mkdir(parents=True, exist_ok=True)
    dataset = full_bundle.dataset.copy()
    sealed = (dataset.X_test, np.asarray(dataset.y_test).copy())
    dataset.X_test = None
    dataset.y_test = None
    set_seed(args.model_seed)
    trainer, family = make_trainer(args, dataset, full_dir)
    stage1, t1 = timed(lambda: trainer.warmup_selectors(epochs=args.warmup_epochs))
    stage2, t2 = timed(lambda: trainer.refine_selectors_fixed_policy(args.stage2_steps_per_action))
    stage3, t3 = timed(lambda: trainer.joint_train(args.stage3_steps))
    trainer.restore_best()
    cleaning_seconds = t1 + t2 + t3
    artifact = save_cleaned_outputs(trainer.env.dataset, full_dir, {
        "artifact_type": "exp1_full_baseline_cleaned", "strategy": "full",
    })
    evaluation = evaluate_mlp20(trainer.env.dataset, sealed, args.seed, config)
    write_csv(full_dir / "stage3_operations.csv", log_rows(stage3))
    result = {
        "dataset": config._active_dataset,
        "seed": int(args.seed),
        "training_percentage": 100,
        "strategy": "full",
        "accuracy": evaluation["accuracy"],
        "validation_accuracy": evaluation["validation_accuracy"],
        "training_seconds": float(cleaning_seconds),
        "transfer_seconds": 0.0,
        "total_seconds": float(cleaning_seconds),
        "final_mlp_fit_seconds_excluded": evaluation["final_mlp_fit_seconds_excluded"],
        "stage1_seconds_including_error_detection": float(t1),
        "stage2_seconds": float(t2),
        "stage3_seconds": float(t3),
        "cleaned_dataset": str(artifact),
        "cleaning_downstream_family": family,
        "final_evaluator": evaluation,
        "source_stage1": stage1,
        "source_stage2_steps": len(stage2),
        "source_stage3_steps": len(stage3),
    }
    json_dump(full_dir / "result.json", result)
    return result


def stats(values):
    values = [float(value) for value in values]
    return {
        "mean": statistics.fmean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def aggregate(output_root):
    results = []
    for path in Path(output_root).glob("**/result.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if {"dataset", "seed", "training_percentage", "strategy", "accuracy"}.issubset(row):
            results.append(row)
    results.sort(key=lambda row: (row["dataset"], row["training_percentage"], row["strategy"], row["seed"]))
    flat = [{
        "dataset": row["dataset"], "seed": row["seed"],
        "training_percentage": row["training_percentage"], "strategy": row["strategy"],
        "accuracy": row["accuracy"], "validation_accuracy": row["validation_accuracy"],
        "training_seconds": row["training_seconds"], "transfer_seconds": row["transfer_seconds"],
        "total_seconds": row["total_seconds"],
        "final_mlp_fit_seconds_excluded": row["final_mlp_fit_seconds_excluded"],
        "cleaned_dataset": row["cleaned_dataset"],
    } for row in results]
    write_csv(Path(output_root) / "per_seed_results.csv", flat)
    grouped = {}
    for row in results:
        grouped.setdefault((row["dataset"], row["training_percentage"], row["strategy"]), []).append(row)
    aggregate_rows = []
    for (dataset, percentage, strategy), group in sorted(grouped.items()):
        accuracy = stats([row["accuracy"] for row in group])
        training = stats([row["training_seconds"] for row in group])
        total = stats([row["total_seconds"] for row in group])
        aggregate_rows.append({
            "dataset": dataset, "training_percentage": percentage, "strategy": strategy,
            "seeds": ",".join(str(row["seed"]) for row in group),
            "accuracy_mean": accuracy["mean"], "accuracy_sample_std": accuracy["sample_std"],
            "training_seconds_mean": training["mean"], "training_seconds_sample_std": training["sample_std"],
            "total_seconds_mean": total["mean"], "total_seconds_sample_std": total["sample_std"],
        })
    write_csv(Path(output_root) / "aggregate_results.csv", aggregate_rows)
    json_dump(Path(output_root) / "aggregate_results.json", aggregate_rows)
    return aggregate_rows


def run_matrix(config):
    output_root = Path(config.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    experiment = {
        "name": "Exp-1 Subsec-to-full policy transfer",
        "datasets": config.datasets,
        "seeds": config.seeds,
        "percentages": config.percentages,
        "strategies": config.strategies,
        "timing": "Stage I + Stage II + Stage III includes detection; final MLP20 excluded",
        "subset_policy": "nested within existing prepared train; validation/test unchanged",
        "final_evaluator": "batched MLP, 20 epochs, hidden_dims=(128,64)",
        "arguments": vars(config),
    }
    json_dump(output_root / "experiment_manifest.json", experiment)
    for dataset_name in config.datasets:
        config._active_dataset = dataset_name
        for seed in config.seeds:
            full_bundle = load_full_bundle(dataset_name, seed, config.noise_rate)
            mappings = nested_indices(full_bundle.dataset.y_train, seed, config.percentages)
            seed_root = output_root / dataset_name / ("seed_%d" % seed)
            json_dump(seed_root / "subset_manifest.json", subset_manifest(full_bundle, seed, mappings))
            args = build_args(config, dataset_name, seed, output_root)
            for percentage in config.percentages:
                config._active_percentage = percentage
                percentage_root = seed_root / ("p%03d" % percentage)
                if percentage == 100:
                    result_path = percentage_root / "full" / "result.json"
                    if result_path.exists() and not config.force:
                        continue
                    run_full_baseline(config, args, full_bundle, percentage_root / "full")
                    aggregate(output_root)
                    continue
                source_dir = percentage_root / "source"
                timing_path = source_dir / "timing.json"
                checkpoints_exist = (
                    (source_dir / "policy_checkpoint.pt").is_file()
                    and (source_dir / "selector_checkpoint.pkl").is_file()
                    and timing_path.is_file()
                )
                if config.force or not checkpoints_exist:
                    _, source_timing = train_source(
                        config, args, full_bundle, mappings[percentage], percentage, source_dir,
                    )
                else:
                    source_timing = json.loads(timing_path.read_text(encoding="utf-8"))
                for strategy in config.strategies:
                    target_dir = percentage_root / strategy
                    if (target_dir / "result.json").exists() and not config.force:
                        continue
                    run_transfer(
                        config, args, full_bundle, source_dir, strategy,
                        target_dir, source_timing,
                    )
                    aggregate(output_root)
    return aggregate(output_root)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["movie", "cifar100", "agnews"],
                        choices=["movie", "cifar100", "agnews"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[61, 62, 63, 64, 65])
    parser.add_argument("--percentages", type=int, nargs="+", default=[20, 40, 60, 80, 100],
                        choices=[20, 40, 60, 80, 100])
    parser.add_argument("--strategies", nargs="+", default=["frozen", "fine_tune"],
                        choices=["frozen", "fine_tune"])
    parser.add_argument("--noise-rate", type=int, default=30, choices=[10, 20, 30, 40, 50])
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--warmup-epochs", type=int, default=6)
    parser.add_argument("--stage2-steps-per-action", type=int, default=3)
    parser.add_argument("--stage3-steps", type=int, default=100)
    parser.add_argument("--budget-ratio", type=float, default=0.04)
    parser.add_argument("--lambda-noise-reduction", type=float, default=0.5)
    parser.add_argument("--cleaning-tabular-epochs", type=int, default=40)
    parser.add_argument("--cleaning-image-epochs", type=int, default=30)
    parser.add_argument("--image-batch-size", type=int, default=128)
    parser.add_argument("--image-backbone", default="resnet50_pretrained")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--use-proxy-reward", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-differential-training", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stage3-early-stop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args()


def main():
    config = parse_args()
    if config.aggregate_only:
        print(json.dumps(aggregate(config.output_root), indent=2, ensure_ascii=False))
        return
    result = run_matrix(config)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
