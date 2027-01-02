"""Run one ARGO_Full experiment with a sealed final test split."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from argo.data.io_utils import save_dataset_artifact
from argo.data.paper_registry import PAPER_DATASETS, audit_paper_data, build_paper_bundle
from argo.data.paper_targets import PAPER_ARGO_ACCURACY, PAPER_DIRTY_ACCURACY
from argo.governance.trainer import ARGOTrainer
from argo.models.downstream_model import DownstreamModel
from argo.models.state_encoder import StateEncoder
from argo.rl.env import ARGOEnv
from argo.rl.ppo_agent import PPOAgent
from argo.selectors.modality_aware_selectors import build_selectors_for_dataset
from argo.selectors.neural_selector import (
    get_selector_correction_config,
    set_selector_correction_config,
)

_LIGHT_GOVERNANCE_BACKBONES = frozenset(
    {"cifar_light_resnet", "light_resnet", "lightweight_resnet"}
)


def is_light_governance_backbone(name: str) -> bool:
    return str(name or "").lower() in _LIGHT_GOVERNANCE_BACKBONES


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reproduce one ARGO_Full dataset/rate run without test-set leakage."
    )
    parser.add_argument("--dataset", choices=PAPER_DATASETS)
    parser.add_argument("--data-root", help="Dataset-specific root. Overrides the server manifest.")
    parser.add_argument("--path-manifest", help="JSON object mapping dataset names to roots.")
    parser.add_argument("--audit-data", action="store_true", help="Only report configured dataset availability.")
    parser.add_argument("--noise-rate", type=int, default=30, choices=[10, 20, 30, 40, 50])
    parser.add_argument("--seed", type=int, default=61,
                        help="Select an existing prepared seed under official_datasets_20261029 (61-65).")
    parser.add_argument(
        "--model-seed", type=int, default=None,
        help=(
            "Optional fixed algorithm/model seed. When omitted it follows --seed "
            "for backward compatibility. Set this while varying --seed to change "
            "only the prepared dataset split/corruption seed."
        ),
    )
    parser.add_argument("--max-samples", type=int, default=0, help="0 uses the full paper split.")
    parser.add_argument("--output-root", default="outputs/paper_reproduction")
    parser.add_argument("--warmup-epochs", type=int, default=6)
    parser.add_argument(
        "--stage1-selection",
        choices=("ed2_ilde", "low_loss"),
        default="ed2_ilde",
        help=(
            "Stage I clean bootstrap: ed2_ilde (paper ILDE/ED2) or low_loss "
            "(short downstream fit + lowest-loss top-30%% rows, no ILDE)."
        ),
    )
    parser.add_argument(
        "--stage1-classifier-epochs",
        type=int,
        default=5,
        help="Tabular only: epochs for the Stage-I loss-ranking classifier.",
    )
    parser.add_argument(
        "--stage1-downstream-epoch-ratio",
        type=float,
        default=0.30,
        help=(
            "Image/text low_loss: Stage-I classifier epochs = "
            "ratio * --image-epochs (e.g. 0.3 * 30 = 9)."
        ),
    )
    parser.add_argument("--lambda-noise-reduction", type=float, default=0.0,
                        help="Reward weight for normalized per-step estimated noisy-row reduction; 0 preserves the original reward.")
    parser.add_argument(
        "--stage1-parallel-selectors",
        type=int,
        default=0,
        help="Ignored (kept for old scripts). Stage I always uses one shared GPU forward pass then serial selector warmups.",
    )
    parser.add_argument("--stage2-steps-per-action", type=int, default=3)
    parser.add_argument("--stage3-steps", type=int, default=100)
    parser.add_argument("--budget-ratio", type=float, default=0.04)
    parser.add_argument("--movie-aug-pool-ratio", type=float, default=0.20)
    parser.add_argument("--movie-aug-oof-threshold", type=float, default=0.65)
    parser.add_argument("--movie-aug-minority-share", type=float, default=0.65)
    parser.add_argument("--movie-aug-mixup-frac", type=float, default=0.50)
    parser.add_argument("--movie-aug-step-scale", type=float, default=0.10)
    parser.add_argument("--movie-aug-semantic-share", type=float, default=0.0)
    parser.add_argument("--movie-aug-max-uses", type=int, default=0)
    parser.add_argument("--use-proxy-reward", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-differential-training", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exact-eval-interval", type=int, default=10)
    parser.add_argument("--full-retrain-modified-ratio", type=float, default=0.20)
    parser.add_argument(
        "--safe-governance",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Optional accuracy-safety extension: commit only exact validation "
            "improvements. Disabled by default because exact transactional commits "
            "bypass the paper proxy/differential fast paths."
        ),
    )
    parser.add_argument(
        "--rollback-on-negative",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Optional safety heuristic; disabled by default because it is not part of the paper algorithm.",
    )
    parser.add_argument(
        "--stage3-early-stop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Stop Stage III when periodic lightweight val probes show low gain "
            "(CIFAR pilot default: on; use --no-stage3-early-stop to disable)."
        ),
    )
    parser.add_argument(
        "--stage3-probe-interval",
        type=int,
        default=10,
        help="Re-score validation every N Stage-III steps (no extra full retrain).",
    )
    parser.add_argument(
        "--stage3-early-stop-probe",
        choices=("periodic_lightweight", "full_retrain_checkpoint", "both"),
        default="periodic_lightweight",
        help="Early-stop probe mode (default: lightweight val score only).",
    )
    parser.add_argument("--stage3-min-val-gain", type=float, default=0.0006)
    parser.add_argument("--stage3-low-gain-patience", type=int, default=3)
    parser.add_argument("--stage3-min-steps", type=int, default=60)
    parser.add_argument("--best-tiebreak-val-loss", action="store_true",
                        help="Method extension: on val-accuracy ties, prefer the checkpoint with lower mean val cross-entropy. Default off preserves the paper selection rule.")
    parser.add_argument("--ablate-state", nargs="*", default=[], choices=["s_g", "s_o", "s_h", "s_delta"])
    parser.add_argument("--flat-policy", action="store_true", help="w/o Hierarchy (legacy rank-only): heuristic-only selectors, hierarchical PPO kept")
    parser.add_argument("--flat-joint-policy", action="store_true", help="w/o Hierarchy (paper-faithful): heuristic-only selectors + single flat governor jointly exploring operation-instance combinations in Stage III (flat_stage3.py)")
    parser.add_argument("--human-feedback", action="store_true", help="w/ Human: simulated human feedback via model consensus")
    parser.add_argument("--skip-stage1-warmup", action="store_true", help="w/o Stage I: skip supervised selector warm start")
    parser.add_argument("--save-dataset-artifacts", action="store_true")
    parser.add_argument(
        "--save-final-state-artifact", action="store_true",
        help="Additionally save the Stage-III end state (before restore_best) as "
             "final_state_dataset.pkl. Opt-in only; default behavior unchanged.",
    )
    parser.add_argument(
        "--validation-only", action="store_true",
        help=(
            "Run and save using train/validation only. The sealed test split is "
            "not scored; use this for all tuning and ablation work."
        ),
    )
    parser.add_argument(
        "--downstream-mode",
        choices=["native"],
        default="native",
        help=(
            "Use the requested native downstream families: current ResNet for "
            "images, current logistic model for text, and a tabular MLP."
        ),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--image-epochs", type=int, default=30)
    parser.add_argument("--image-batch-size", type=int, default=128)
    parser.add_argument("--image-lr", type=float, default=0.003)
    parser.add_argument("--image-backbone", default="resnet50_pretrained")
    parser.add_argument(
        "--image-resnet-layers",
        type=int,
        nargs=4,
        default=(2, 2, 2, 2),
        metavar=("L1", "L2", "L3", "L4"),
        help="ResNet blocks per stage for cifar_light_resnet (e.g. 2 2 2 2 or 1 1 1 1).",
    )
    parser.add_argument(
        "--image-width-multiplier",
        type=float,
        default=0.75,
        help=(
            "Channel width scale for cifar_light_resnet during cleaning "
            "(1.0=ResNet18 full ~11M params; 0.75≈6.3M; 0.5≈2.8M). Ignored for labelwave."
        ),
    )
    parser.add_argument(
        "--final-image-backbone", default=None,
        help="Image backbone used only for final evaluation after cleaning.",
    )
    parser.add_argument(
        "--final-image-resnet-layers",
        type=int,
        nargs=4,
        default=None,
        metavar=("L1", "L2", "L3", "L4"),
        help="ResNet blocks for final cifar_light_resnet (default: same as cleaning).",
    )
    parser.add_argument(
        "--final-image-width-multiplier",
        type=float,
        default=None,
        help="Width scale for final image model (default: 1.0 when final backbone is labelwave).",
    )
    parser.add_argument(
        "--final-image-epochs",
        type=int,
        default=None,
        help="If set, retrain the frozen cleaned data with this many image epochs.",
    )
    parser.add_argument("--final-image-lr", type=float, default=None)
    parser.add_argument("--tabular-epochs", type=int, default=40)
    parser.add_argument("--tabular-batch-size", type=int, default=256)
    parser.add_argument("--tabular-lr", type=float, default=0.001)
    parser.add_argument(
        "--tabular-gradient-drop-schedule",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Drop whole batch gradients according to the Stage-III governance step.",
    )
    parser.add_argument("--tabular-gradient-drop-shape", type=float, default=1.0)
    parser.add_argument("--tabular-gradient-drop-start", type=float, default=0.62)
    parser.add_argument("--tabular-gradient-drop-min-step", type=int, default=100)
    parser.add_argument("--tabular-gradient-drop-end-step", type=int, default=200)
    parser.add_argument("--tabular-gradient-drop-end", type=float, default=0.35)
    parser.add_argument(
        "--tabular-hidden-dims", type=int, nargs="+", default=[128, 64],
        help="Hidden layer widths for the existing tabular MLP; tune on validation only.",
    )
    parser.add_argument(
        "--final-tabular-hidden-dims", type=int, nargs="+", default=None,
        help=(
            "Optional hidden layer widths used only to train/evaluate the final "
            "classifier after cleaning. ARGO cleaning keeps --tabular-hidden-dims."
        ),
    )
    parser.add_argument(
        "--selector-correction-heads",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Paper Sec. 3.3/4.1 dual-head fidelity. Enables (a) the Relabel "
            "correction head pi_corr(v_hat|u) to actually produce the applied "
            "label instead of idling, (b) Eq. (8) reward updates for the Repair "
            "correction head, and (c) the cross-entropy branch of Eq. (7) for "
            "categorical attributes during repair. Enabled by default for the "
            "paper-faithful selector implementation."
        ),
    )
    parser.add_argument(
        "--no-relabel-correction-head", action="store_true",
        help="With --selector-correction-heads: disable only the relabel head.",
    )
    parser.add_argument(
        "--no-repair-reward-updates", action="store_true",
        help="With --selector-correction-heads: disable only Eq. (8) repair updates.",
    )
    parser.add_argument(
        "--no-repair-categorical-ce", action="store_true",
        help="With --selector-correction-heads: disable only the categorical CE branch.",
    )
    parser.add_argument(
        "--correction-blend", type=float, default=1.0,
        help=(
            "Weight of the relabel correction-head log-prior relative to the "
            "model evidence when the two are combined into pi_corr (default 1.0)."
        ),
    )
    parser.add_argument(
        "--strict-paper-protocol",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Fail closed when split provenance, sample counts, training-only noise, "
            "or an independent labeled test split cannot be audited."
        ),
    )
    parser.add_argument(
        "--dirty-baseline-tolerance",
        type=float,
        default=0.02,
        help="Maximum allowed amount by which the Dirty baseline may fall below the paper.",
    )
    parser.add_argument(
        "--baseline-only", action="store_true",
        help="Optional diagnostic: fit the configured native downstream model on dirty data and stop.",
    )
    parser.add_argument(
        "--exclude-actions",
        nargs="*",
        default=[],
        help="Drop these governance actions (e.g. remove) after the dataset default set is built.",
    )
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def effective_model_seed(args):
    """Return the algorithm seed independently of the prepared-data seed."""
    model_seed = getattr(args, "model_seed", None)
    return args.seed if model_seed is None else int(model_seed)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def detach_sealed_test_split(dataset):
    """Remove the final test split from the object visible to ARGO.

    Keeping ``y_test`` on the mutable governance object makes accidental test
    access possible even when current selectors do not use it.  The runner owns
    the detached arrays and exposes them only after the cleaned dataset and
    downstream configuration have been frozen.
    """
    if dataset.X_test is None or dataset.y_test is None:
        raise RuntimeError("paper run requires a sealed X_test/y_test split")
    sealed = (dataset.X_test, np.asarray(dataset.y_test).copy())
    dataset.X_test = None
    dataset.y_test = None
    return sealed


def strip_hidden_oracle_fields(dataset):
    """Delete clean-reference fields that governance must never inspect."""
    removed = []
    for name in (
        "X_train_clean", "y_train_clean", "y_val_clean",
        "y_aug_pool_clean", "protected_clean_mask",
    ):
        if getattr(dataset, name, None) is not None:
            removed.append(name)
            setattr(dataset, name, None)

    metadata = getattr(dataset, "metadata", None) or {}
    observed_pool = bool(metadata.get("augmentation_pool_is_observed_only", False))
    derived_pool = bool(metadata.get("augmentation_pool_derived_from_train", False))
    if not (observed_pool or derived_pool) and (
        getattr(dataset, "X_aug_pool", None) is not None
        or getattr(dataset, "y_aug_pool", None) is not None
    ):
        dataset.X_aug_pool = None
        dataset.y_aug_pool = None
        removed.extend(["X_aug_pool", "y_aug_pool"])
    return sorted(set(removed))


def build_reproducibility_manifest(args, modality):
    """Capture exact CLI, model family/settings, code and runtime per run."""
    if modality == "image":
        model = {
            "family": "image_classifier",
            "model_type": "image",
            "backbone": args.image_backbone,
            "final_evaluation_backbone": args.final_image_backbone or args.image_backbone,
            "image_resnet_layers": list(args.image_resnet_layers),
            "image_width_multiplier": args.image_width_multiplier,
            "final_image_resnet_layers": (
                list(args.final_image_resnet_layers)
                if args.final_image_resnet_layers is not None
                else list(args.image_resnet_layers)
            ),
            "final_image_width_multiplier": (
                args.final_image_width_multiplier
                if args.final_image_width_multiplier is not None
                else args.image_width_multiplier
            ),
            "image_epochs": args.image_epochs,
            "final_image_epochs": args.final_image_epochs,
            "batch_size": args.image_batch_size,
            "learning_rate": args.image_lr,
            "final_learning_rate": args.final_image_lr,
            "num_workers": 0,
            "device_request": args.device,
        }
    elif modality == "text":
        model = {
            "family": "SGDClassifier(log_loss)",
            "model_type": "text",
            "loss": "log_loss",
            "penalty": "l2",
            "alpha": 1e-5,
            "max_iter": 30,
            "tol": 1e-4,
            "class_weight": "balanced",
            "average": True,
            "random_state": effective_model_seed(args),
            "text_ensemble_size": 5,
        }
    else:
        model = {
            "family": "TabularMLP",
            "model_type": "tabular_neural",
            "epochs": args.tabular_epochs,
            "batch_size": args.tabular_batch_size,
            "learning_rate": args.tabular_lr,
            "hidden_dims": list(args.tabular_hidden_dims),
            "cleaning_hidden_dims": list(args.tabular_hidden_dims),
            "final_hidden_dims": list(
                args.final_tabular_hidden_dims or args.tabular_hidden_dims
            ),
            "weight_decay": 1e-4,
            "device_request": args.device,
        }

    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except Exception as exc:
        revision = f"unavailable: {exc}"

    packages = {}
    from importlib.metadata import version
    for name in ("numpy", "scikit-learn", "torch", "torchvision", "joblib"):
        try:
            packages[name] = version(name)
        except Exception:
            packages[name] = None

    accelerator = {"cuda_available": False, "device_name": None}
    try:
        import torch
        accelerator["cuda_available"] = bool(torch.cuda.is_available())
        if accelerator["cuda_available"]:
            accelerator["device_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass

    import os
    return {
        "command": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        "arguments": vars(args),
        "seed": args.seed,
        "dataset_seed": args.seed,
        "model_seed": effective_model_seed(args),
        "seeded_generators": ["random", "numpy", "torch", "torch_cuda_if_available"],
        "model": model,
        "argo": {
            "stage1_warmup_epochs": args.warmup_epochs,
            "stage2_steps_per_action": args.stage2_steps_per_action,
            "stage3_steps": args.stage3_steps,
            "per_action_budget_ratio": args.budget_ratio,
            "proxy_reward": args.use_proxy_reward,
            "differential_training": args.use_differential_training,
            "exact_eval_interval": args.exact_eval_interval,
            "full_retrain_modified_ratio": args.full_retrain_modified_ratio,
            "safe_governance": args.safe_governance,
            "tabular_gradient_drop": {
                "enabled_during_governance": bool(args.tabular_gradient_drop_schedule),
                "enabled_during_final_evaluation": False,
                "shape": float(args.tabular_gradient_drop_shape),
                "start_ratio_at_step_0": float(args.tabular_gradient_drop_start),
                "minimum_ratio_step": int(args.tabular_gradient_drop_min_step),
                "end_step": int(args.tabular_gradient_drop_end_step),
                "end_ratio": float(args.tabular_gradient_drop_end),
            },
            "rollback_on_negative": args.rollback_on_negative,
            "strict_paper_protocol": args.strict_paper_protocol,
            "selector_correction_heads": {
                "relabel_correction_head": (
                    args.selector_correction_heads and not args.no_relabel_correction_head
                ),
                "repair_reward_updates": (
                    args.selector_correction_heads and not args.no_repair_reward_updates
                ),
                "repair_categorical_ce": (
                    args.selector_correction_heads and not args.no_repair_categorical_ce
                ),
                "correction_blend": args.correction_blend,
            },
        },
        "code": {
            "git_revision": revision,
            "repository_root": str(Path(__file__).resolve().parent),
            "source_files_sha256": {
                str(source.relative_to(Path(__file__).resolve().parent)): sha256_file(source)
                for source in sorted(
                    [Path(__file__).resolve()]
                    + list((Path(__file__).resolve().parent / "argo").rglob("*.py"))
                )
            },
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": packages,
            "accelerator": accelerator,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "paper_downstream_comparable": False,
    }


def build_downstream(args, dataset):
    """Build the declared downstream family without silently mixing protocols."""
    modality = str(getattr(dataset, "modality", "tabular") or "tabular").lower()
    if modality == "image":
        return DownstreamModel(
            random_state=effective_model_seed(args),
            model_type="image",
            device=args.device,
            image_epochs=args.image_epochs,
            image_batch_size=args.image_batch_size,
            image_lr=args.image_lr,
            image_backbone=args.image_backbone,
            image_resnet_layers=tuple(getattr(args, "image_resnet_layers", (2, 2, 2, 2))),
            image_width_multiplier=float(getattr(args, "image_width_multiplier", 0.75)),
        ), "ImageClassifier(%s)" % args.image_backbone
    if modality == "text":
        return DownstreamModel(
            random_state=effective_model_seed(args),
            model_type="text",
            device="cpu",
        ), "SGDClassifier(log_loss)"
    return DownstreamModel(
        random_state=effective_model_seed(args),
        model_type="tabular_neural",
        device=args.device,
        tabular_epochs=args.tabular_epochs,
        tabular_batch_size=args.tabular_batch_size,
        tabular_lr=args.tabular_lr,
        tabular_hidden_dims=tuple(getattr(args, "tabular_hidden_dims", (128, 64))),
        tabular_gradient_drop_schedule=bool(
            getattr(args, "tabular_gradient_drop_schedule", False)
        ),
        tabular_gradient_drop_shape=float(
            getattr(args, "tabular_gradient_drop_shape", 1.0)
        ),
        tabular_gradient_drop_start=float(
            getattr(args, "tabular_gradient_drop_start", 0.62)
        ),
        tabular_gradient_drop_min_step=int(
            getattr(args, "tabular_gradient_drop_min_step", 100)
        ),
        tabular_gradient_drop_end_step=int(
            getattr(args, "tabular_gradient_drop_end_step", 200)
        ),
        tabular_gradient_drop_end=float(
            getattr(args, "tabular_gradient_drop_end", 0.35)
        ),
    ), "TabularMLP"

def main():
    args = parse_args()
    if args.audit_data:
        print(json.dumps(audit_paper_data(args.path_manifest), indent=2, ensure_ascii=False))
        return
    if not args.dataset:
        raise SystemExit("--dataset is required unless --audit-data is used")

    set_seed(effective_model_seed(args))
    wall_started = time.perf_counter()
    bundle = build_paper_bundle(
        args.dataset,
        data_root=args.data_root,
        path_manifest=args.path_manifest,
        noise_rate=args.noise_rate,
        max_samples=None if args.max_samples <= 0 else args.max_samples,
        random_state=args.seed,
        strict_protocol=args.strict_paper_protocol,
        native_features=args.downstream_mode == "native",
    )
    dataset = bundle.dataset
    modality = str(getattr(dataset, "modality", "tabular") or "tabular").lower()
    if (
        modality == "image"
        and is_light_governance_backbone(args.image_backbone)
        and args.final_image_backbone is None
        and args.final_image_epochs is not None
    ):
        args.final_image_backbone = "labelwave_resnet18"
        print(
            "[image] light governance backbone → final labelwave_resnet18 for test comparability",
            flush=True,
        )
    sealed_X_test, sealed_y_test = detach_sealed_test_split(dataset)
    stripped_oracle_fields = strip_hidden_oracle_fields(dataset)
    bundle.audit["test_split_detached_during_governance"] = True
    bundle.audit["hidden_oracle_fields_stripped"] = stripped_oracle_fields

    output_dir = (
        Path(args.output_root) / args.dataset / ("noise_%d" % args.noise_rate) /
        ("seed_%d" % args.seed)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = build_reproducibility_manifest(
        args, str(getattr(dataset, "modality", "tabular") or "tabular").lower()
    )
    run_config_path = output_dir / "run_config.json"
    run_config_path.write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    if args.save_dataset_artifacts:
        save_dataset_artifact(
            dataset, output_dir / "input_frozen_dataset.pkl",
            metadata={"artifact_type": "paper_input", "audit": bundle.audit},
        )

    baseline_started = time.perf_counter()
    baseline_model = None
    dirty_validation_accuracy = None
    paper_dirty = PAPER_DIRTY_ACCURACY.get(args.dataset)

    if args.baseline_only:
        baseline_model, _ = build_downstream(args, dataset)
        baseline_model.fit(dataset.X_train, dataset.y_train)
        dirty_validation_accuracy = float(
            baseline_model.score(dataset.X_val, dataset.y_val)
        )
        dirty_test_accuracy = (
            None if args.validation_only
            else float(baseline_model.score(sealed_X_test, sealed_y_test))
        )
        dirty_gap = (
            dirty_test_accuracy - paper_dirty
            if paper_dirty is not None and dirty_test_accuracy is not None else None
        )
        dirty_gate_passed = dirty_gap is None or dirty_gap >= -args.dirty_baseline_tolerance
        result = {
            "dataset": args.dataset,
            "seed": args.seed,
            "dataset_seed": args.seed,
            "model_seed": effective_model_seed(args),
            "data_audit": bundle.audit,
            "feature_shape": list(dataset.X_train.shape),
            "dirty_validation_accuracy": dirty_validation_accuracy,
            "dirty_test_accuracy": dirty_test_accuracy,
            "elapsed_seconds": time.perf_counter() - baseline_started,
            "strict_paper_protocol": args.strict_paper_protocol,
            "dirty_baseline_tolerance": args.dirty_baseline_tolerance,
            "paper_dirty_gate_passed": dirty_gate_passed,
        }
        result["paper_reported_dirty_accuracy"] = paper_dirty
        result["difference_from_paper_dirty_accuracy"] = dirty_gap
        result_path = output_dir / "dirty_baseline.json"
        with result_path.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False, default=str)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    # A low Dirty baseline is diagnostic evidence, not a reason to skip ARGO:
    # the user's acceptance criterion applies to the final ARGO result.  Keep
    # the warning in the manifest and continue without using the test score for
    # any model, selector, or policy choice.

    correction_cfg = set_selector_correction_config(
        relabel_correction_head=(
            args.selector_correction_heads and not args.no_relabel_correction_head
        ),
        repair_reward_updates=(
            args.selector_correction_heads and not args.no_repair_reward_updates
        ),
        repair_categorical_ce=(
            args.selector_correction_heads and not args.no_repair_categorical_ce
        ),
        correction_blend=args.correction_blend,
    )
    print(f"[selector] dual-head correction config: {correction_cfg.as_dict()}")
    actions, selectors, modality = build_selectors_for_dataset(dataset)
    if args.dataset == "movie":
        dataset.metadata["movie_augmentation_config"] = {
            "pool_ratio": float(getattr(args, "movie_aug_pool_ratio", 0.20)),
            "oof_threshold": float(getattr(args, "movie_aug_oof_threshold", 0.65)),
            "minority_share": float(getattr(args, "movie_aug_minority_share", 0.65)),
            "mixup_frac": float(getattr(args, "movie_aug_mixup_frac", 0.50)),
            "step_scale": float(getattr(args, "movie_aug_step_scale", 0.10)),
            "semantic_share": float(getattr(args, "movie_aug_semantic_share", 0.0)),
            "max_uses": int(getattr(args, "movie_aug_max_uses", 0)),
        }
        if "augment" in selectors:
            selectors["augment"].selection_budget_scale = float(
                getattr(args, "movie_aug_step_scale", 0.10)
            )
            selectors["augment"].max_aug_pool_uses = int(
                getattr(args, "movie_aug_max_uses", 0)
            )
    if args.exclude_actions:
        drop = {str(name) for name in args.exclude_actions}
        actions = [name for name in actions if name not in drop]
        selectors = {name: selector for name, selector in selectors.items() if name not in drop}
        print(f"[actions] excluded={sorted(drop)} remaining={actions}", flush=True)
    if args.flat_policy or args.flat_joint_policy:
        for _sel in selectors.values():
            if hasattr(_sel, "policy_rank_weight"):
                _sel.policy_rank_weight = 0.0
        print("[ablation] flat-policy: selector policy_rank_weight=0 (heuristic-only)", flush=True)
    if args.flat_joint_policy:
        print("[ablation] flat-joint-policy: Stage III uses a single flat governor over operation-instance combinations (paper Sec. 6.3.1)", flush=True)
    # Native families follow the requested current-parameter differential path.
    model, downstream_family = build_downstream(args, dataset)
    encoder = StateEncoder(
        action_dim=len(actions), history_len=5,
        max_steps=args.stage2_steps_per_action * max(1, len(actions) - 1) + args.stage3_steps,
        ablate_components=args.ablate_state,
    )
    agent = PPOAgent(
        actions, state_encoder=encoder, device="cpu",
        random_state=effective_model_seed(args),
    )
    env = ARGOEnv(
        dataset, model, encoder, selectors,
        budget_ratio=args.budget_ratio,
        rollback_on_negative=args.rollback_on_negative,
        use_differential_training=args.use_differential_training,
        # Direct Eq. (12) updates the current native model; periodic checkpoints
        # rebuild the same model family on the complete current dataset.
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
    stage1_gov_epochs = (
        int(args.image_epochs)
        if str(getattr(dataset, "modality", "") or "").lower() == "image"
        else int(args.tabular_epochs)
    )
    trainer = ARGOTrainer(
        env, agent,
        save_best_csv=None,
        save_best_dataset=(str(output_dir / "best_cleaned_dataset.pkl") if args.save_dataset_artifacts else None),
        proxy_reward_trainer=proxy,
        stage1_parallel_selectors=args.stage1_parallel_selectors,
        stage1_selection=args.stage1_selection,
        stage1_classifier_epochs=args.stage1_classifier_epochs,
        stage1_downstream_epoch_ratio=args.stage1_downstream_epoch_ratio,
        stage1_governance_epochs=stage1_gov_epochs,
        stage3_early_stop=args.stage3_early_stop,
        stage3_probe_interval=args.stage3_probe_interval,
        stage3_min_val_gain=args.stage3_min_val_gain,
        stage3_low_gain_patience=args.stage3_low_gain_patience,
        stage3_min_steps=args.stage3_min_steps,
        stage3_early_stop_probe_mode=args.stage3_early_stop_probe,
        best_tiebreak_val_loss=args.best_tiebreak_val_loss,
    )

    stage1_started = time.perf_counter()
    stage1_cpu_started = time.process_time()
    stage1 = trainer.warmup_selectors(
        epochs=args.warmup_epochs,
        selector_epochs=(0 if args.skip_stage1_warmup else None),
    )
    stage1_seconds = time.perf_counter() - stage1_started
    stage1_cpu_seconds = time.process_time() - stage1_cpu_started
    # Simulated human feedback provider (w/ Human ablation)
    _feedback_provider = None
    if args.human_feedback:
        from argo.governance.feedback import HumanFeedback
        def _make_human_provider(ds, mdl):
            def _provider(env, action_id, action_name, indices, modifications):
                import numpy as _np
                if action_name == 'noop' or len(indices) == 0:
                    return HumanFeedback(action_acceptance=-0.2)
                y_cur = _np.asarray(env.dataset.y_train)
                probs = mdl.predict_proba(env.dataset.X_train)
                pred = probs.argmax(axis=1)
                conf = probs.max(axis=1)
                accepted, rejected, corrected = [], [], {}
                for idx in indices:
                    idx = int(idx)
                    if idx >= len(y_cur):
                        accepted.append(idx); continue
                    if action_name == 'remove':
                        (accepted if (pred[idx] != y_cur[idx] and conf[idx] >= 0.6) else rejected).append(idx)
                    elif action_name == 'relabel':
                        if conf[idx] >= 0.6 and pred[idx] != y_cur[idx]:
                            accepted.append(idx); corrected[idx] = int(pred[idx])
                        else:
                            rejected.append(idx)
                    else:
                        accepted.append(idx)
                acc_rate = len(accepted) / max(1, len(indices))
                return HumanFeedback(accepted_indices=accepted, rejected_indices=rejected,
                                     corrected_labels=corrected, action_acceptance=acc_rate * 0.8)
            return _provider
        _feedback_provider = _make_human_provider(dataset, model)
        print('[ablation] human-feedback: simulated via model consensus', flush=True)
    stage2_started = time.perf_counter()
    stage2_cpu_started = time.process_time()
    stage2_logs = trainer.refine_selectors_fixed_policy(args.stage2_steps_per_action, feedback_provider=_feedback_provider)
    stage2_seconds = time.perf_counter() - stage2_started
    stage2_cpu_seconds = time.process_time() - stage2_cpu_started
    stage3_started = time.perf_counter()
    stage3_cpu_started = time.process_time()
    if args.flat_joint_policy:
        from flat_stage3 import run_flat_stage3
        stage3_logs = run_flat_stage3(
            trainer, args.stage3_steps,
            feedback_provider=_feedback_provider,
            random_state=effective_model_seed(args),
        )
    else:
        stage3_logs = trainer.joint_train(args.stage3_steps, feedback_provider=_feedback_provider)
    stage3_seconds = time.perf_counter() - stage3_started
    stage3_cpu_seconds = time.process_time() - stage3_cpu_started
    if args.save_final_state_artifact:
        save_dataset_artifact(
            env.dataset, output_dir / "final_state_dataset.pkl",
            metadata={
                "artifact_type": "stage3_final_state",
                "requested_steps": int(args.stage3_steps),
                "executed_steps": len(stage3_logs),
                "note": "State after Stage III, before restore_best(); opt-in Figure-5a protocol.",
            },
        )
    trainer.restore_best()

    cleaning_seconds_before_final_test = time.perf_counter() - wall_started
    final_eval_started = time.perf_counter()
    final_args = args
    # The schedule governs ARGO's operation-feedback model only.  The frozen
    # cleaned artifact is always evaluated by an ordinary full-gradient model.
    if getattr(args, "tabular_gradient_drop_schedule", False):
        from argparse import Namespace
        final_args = Namespace(**vars(args))
        final_args.tabular_gradient_drop_schedule = False
    if (
        args.final_image_epochs is not None
        or args.final_image_lr is not None
        or args.final_image_backbone is not None
        or args.final_tabular_hidden_dims is not None
    ):
        from argparse import Namespace
        final_args = Namespace(**vars(args))
        if args.final_image_epochs is not None:
            final_args.image_epochs = args.final_image_epochs
        if args.final_image_lr is not None:
            final_args.image_lr = args.final_image_lr
        if args.final_image_backbone is not None:
            final_args.image_backbone = args.final_image_backbone
        if args.final_tabular_hidden_dims is not None:
            final_args.tabular_hidden_dims = args.final_tabular_hidden_dims
        final_bb = str(getattr(final_args, "image_backbone", "") or "").lower()
        if "labelwave" in final_bb:
            final_args.image_width_multiplier = (
                1.0
                if args.final_image_width_multiplier is None
                else float(args.final_image_width_multiplier)
            )
            final_args.image_resnet_layers = tuple(
                args.final_image_resnet_layers or (2, 2, 2, 2)
            )
        else:
            if args.final_image_width_multiplier is not None:
                final_args.image_width_multiplier = float(args.final_image_width_multiplier)
            if args.final_image_resnet_layers is not None:
                final_args.image_resnet_layers = tuple(args.final_image_resnet_layers)
    if getattr(args, "tabular_gradient_drop_schedule", False):
        final_args.tabular_gradient_drop_schedule = False
    final_model, _ = build_downstream(final_args, dataset)
    final_training_started = time.perf_counter()
    final_model.fit(env.dataset.X_train, env.dataset.y_train)
    final_model_training_seconds = time.perf_counter() - final_training_started
    inference_started = time.perf_counter()
    final_validation_accuracy = float(final_model.score(env.dataset.X_val, env.dataset.y_val))
    # In tuning mode the sealed split is never scored.  Otherwise this is the
    # first and only access, after the model and cleaned data are frozen.
    test_accuracy = (
        None if args.validation_only
        else float(final_model.score(sealed_X_test, sealed_y_test))
    )
    final_inference_seconds = time.perf_counter() - inference_started
    final_evaluation_seconds = time.perf_counter() - final_eval_started
    checkpoint_path = output_dir / (
        "final_downstream_native.joblib"
    )
    checkpoint_error = None
    try:
        final_model.save(checkpoint_path, metadata={
            "dataset": args.dataset,
            "noise_rate": args.noise_rate,
            "seed": args.seed,
            "dataset_seed": args.seed,
            "model_seed": effective_model_seed(args),
            "selection_metric": "validation_accuracy inside the ARGO governance loop",
            "test_labels_used_during_cleaning_or_model_selection": False,
            "final_test_evaluations": 0 if args.validation_only else 1,
            "image_backbone": getattr(final_args, "image_backbone", None),
        })
    except Exception as exc:
        checkpoint_error = str(exc)
        print(f"[save] checkpoint failed after scoring: {exc}", flush=True)

    paper_argo = PAPER_ARGO_ACCURACY.get(args.dataset)
    dirty_gap = None
    dirty_gate_passed = None
    numeric_paper_target_reached = (
        None if test_accuracy is None
        else (paper_argo is None or test_accuracy >= paper_argo)
    )
    summary = {
        "dataset": args.dataset,
        "noise_rate": args.noise_rate,
        "seed": args.seed,
        "dataset_seed": args.seed,
        "model_seed": effective_model_seed(args),
        "modality": modality,
        "run_config_path": str(run_config_path),
        "run_config_sha256": sha256_file(run_config_path),
        "run_config": run_config,
        "actions": actions,
        "paper_protocol": {
            "downstream_classifier": {
                "family": downstream_family,
                "image_backbone_during_cleaning": (args.image_backbone if modality == "image" else None),
                "image_backbone_final_evaluation": (getattr(final_args, "image_backbone", None) if modality == "image" else None),
                "learning_rate": (
                    args.image_lr if downstream_family.startswith("ImageClassifier(")
                    else args.tabular_lr if downstream_family == "TabularMLP"
                    else "SGDClassifier internal schedule"
                ),
                "selection": "validation only; sealed test evaluated after freeze",
            },
            "cleaning_tabular_hidden_dims": list(args.tabular_hidden_dims),
            "final_tabular_hidden_dims": list(final_args.tabular_hidden_dims),
            "stage1_epochs": args.warmup_epochs,
            "stage1_selection": args.stage1_selection,
            "stage1_classifier_epochs": args.stage1_classifier_epochs,
            "stage1_downstream_epoch_ratio": args.stage1_downstream_epoch_ratio,
            "lambda_noise_reduction": args.lambda_noise_reduction,
            "best_tiebreak_val_loss": args.best_tiebreak_val_loss,
            "flat_joint_policy": args.flat_joint_policy,
            "stage2_steps_per_action": args.stage2_steps_per_action,
            "stage3_steps": args.stage3_steps,
            "per_action_budget_ratio": args.budget_ratio,
            "test_labels_used_during_cleaning": False,
            "validation_only": args.validation_only,
            "proxy_enabled": args.use_proxy_reward,
            "differential_enabled": args.use_differential_training,
            "selector_correction_heads": get_selector_correction_config().as_dict(),
            "differential_mode": (
                "Eq.12 direct update of current image classifier/logistic/tabular MLP "
                "with periodic same-family full retraining"
            ),
            "rollback_on_negative": args.rollback_on_negative,
            "stage3_early_stop": {
                "enabled": args.stage3_early_stop,
                "probe_mode": args.stage3_early_stop_probe,
                "probe_interval": args.stage3_probe_interval,
                "min_val_gain": args.stage3_min_val_gain,
                "low_gain_patience": args.stage3_low_gain_patience,
                "min_steps": args.stage3_min_steps,
            },
            "safe_governance": args.safe_governance,
            "tabular_gradient_drop": {
                "enabled_during_governance": bool(args.tabular_gradient_drop_schedule),
                "enabled_during_final_evaluation": False,
                "shape": float(args.tabular_gradient_drop_shape),
                "start_ratio_at_step_0": float(args.tabular_gradient_drop_start),
                "minimum_ratio_step": int(args.tabular_gradient_drop_min_step),
                "end_step": int(args.tabular_gradient_drop_end_step),
                "end_ratio": float(args.tabular_gradient_drop_end),
                "accepted_fit_history": list(
                    getattr(env.model, "gradient_drop_history", [])
                ),
            },
            "implementation_mode": "paper_argo_with_user_specified_native_downstream",
            "paper_comparable_downstream": False,
            "strict_paper_protocol": args.strict_paper_protocol,
            "dirty_baseline_tolerance": args.dirty_baseline_tolerance,
        },
        "data_audit": bundle.audit,
        "dirty_preflight": None,
        "baseline_skipped": True,
        "best_validation_accuracy": float(trainer.best_score),
        "final_validation_accuracy": final_validation_accuracy,
        "test_accuracy": test_accuracy,
        "paper_reported_argo_accuracy": paper_argo,
        "difference_from_paper_argo_accuracy": (
            test_accuracy - PAPER_ARGO_ACCURACY[args.dataset]
            if test_accuracy is not None and args.dataset in PAPER_ARGO_ACCURACY else None
        ),
        "numeric_paper_target_reached": numeric_paper_target_reached,
        "paper_result_gate_passed": None,
        "reproduction_status": (
            "validation_only_no_test_access"
            if test_accuracy is None
            else "numeric_target_reached_but_downstream_not_paper_comparable"
            if numeric_paper_target_reached
            else "below_numeric_target_and_downstream_not_paper_comparable"
        ),
        "cleaning_seconds_before_final_test": cleaning_seconds_before_final_test,
        "final_evaluation_seconds_excluded_from_cleaning_time": final_evaluation_seconds,
        "final_model_training_seconds_excluded_from_cleaning_time": final_model_training_seconds,
        "final_validation_and_test_inference_seconds_excluded_from_cleaning_time": final_inference_seconds,
        "final_downstream_checkpoint": (
            {
                "path": str(checkpoint_path),
                "error": checkpoint_error,
            }
            if checkpoint_error
            else {
                "path": str(checkpoint_path),
                "sha256": sha256_file(checkpoint_path),
                "bytes": checkpoint_path.stat().st_size,
            }
        ),
        "stage_seconds": {
            "stage1": stage1_seconds,
            "stage2": stage2_seconds,
            "stage3": stage3_seconds,
        },
        "stage_cpu_seconds": {
            "stage1": stage1_cpu_seconds,
            "stage2": stage2_cpu_seconds,
            "stage3": stage3_cpu_seconds,
        },
        "stage1": stage1,
        "stage2": trainer.summarize_logs(stage2_logs),
        "stage3": trainer.summarize_logs(stage3_logs),
        "stage3_early_stop_outcome": trainer.stage3_early_stop_summary,
        "stage3_full_retrain": getattr(trainer, "stage3_full_retrain_summary", None),
        "stage3_time_breakdown": getattr(trainer, "stage3_time_breakdown", None),
        "overall": trainer.summary(),
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, default=str)
    print(json.dumps({
        "dataset": args.dataset,
        "test_accuracy": test_accuracy,
        "best_validation_accuracy": trainer.best_score,
        "summary": str(summary_path),
        "numeric_paper_target_reached": numeric_paper_target_reached,
    }, indent=2, ensure_ascii=False))
    # The paper number is reporting-only.  Do not turn a final-test comparison
    # into a control signal for another training attempt.


if __name__ == "__main__":
    main()
