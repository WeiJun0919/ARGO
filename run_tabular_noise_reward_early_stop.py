#!/usr/bin/env python3
"""Run a tabular ARGO noise-reward experiment with ED2/ILDE and early stop.

This is a thin, auditable entry point around ``run_paper_reproduction.py``.  It
keeps the original ED2/ILDE Stage-I selector, enables sample-ID-based per-step
noise reduction for injected data or Stage-I-estimated Movie candidates, and
explicitly passes the Stage-III early-stop rule instead of relying on defaults
that may differ between code revisions.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


REPO = Path(__file__).resolve().parent
RUNNER = REPO / "run_paper_reproduction.py"

# Manifest-backed injected datasets plus Movie, whose Stage-I detector results
# supply estimated candidates without using any clean-pair noise oracle.
TABULAR_NOISE_ID_DATASETS = ("tax", "iranian_churn", "smart_factory", "movie")
NOISE_RATES = (10, 20, 30, 40, 50)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=TABULAR_NOISE_ID_DATASETS, required=True)
    parser.add_argument(
        "--noise-rate", type=int, choices=NOISE_RATES, default=30,
        help="Synthetic-noise rate; Movie is real-world noise and ignores this setting.",
    )
    parser.add_argument("--seed", type=int, default=61)
    parser.add_argument("--model-seed", type=int, default=None)
    parser.add_argument("--lambda-noise-reduction", type=float, default=0.5)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--path-manifest", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu", default="2")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--warmup-epochs", type=int, default=6)
    parser.add_argument("--stage2-steps-per-action", type=int, default=3)
    parser.add_argument("--stage3-steps", type=int, default=100)
    parser.add_argument("--budget-ratio", type=float, default=0.04)
    parser.add_argument("--tabular-epochs", type=int, default=40)
    parser.add_argument("--tabular-batch-size", type=int, default=256)
    parser.add_argument("--tabular-lr", type=float, default=0.001)
    parser.add_argument(
        "--cleaning-hidden-dims", type=int, nargs="+", default=[32, 16],
        help="Lightweight MLP used inside ARGO cleaning (default: 32 16).",
    )
    parser.add_argument(
        "--final-hidden-dims", type=int, nargs="+", default=[128, 64],
        help="Original MLP used only after cleaning to calculate final accuracy.",
    )

    # Match the Stage-III rule discussed with the user, explicitly.
    parser.add_argument("--stage3-probe-interval", type=int, default=10)
    parser.add_argument("--stage3-min-val-gain", type=float, default=0.0006)
    parser.add_argument("--stage3-low-gain-patience", type=int, default=3)
    parser.add_argument("--stage3-min-steps", type=int, default=60)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.lambda_noise_reduction <= 0:
        raise SystemExit("--lambda-noise-reduction must be > 0 for this script")
    if not (0 < args.budget_ratio <= 0.04):
        raise SystemExit("--budget-ratio must be in (0, 0.04] in this script")
    if args.stage3_steps <= 0 or args.stage3_min_steps > args.stage3_steps:
        raise SystemExit("stage3-min-steps must be positive and no greater than stage3-steps")
    if args.stage3_probe_interval <= 0 or args.stage3_low_gain_patience <= 0:
        raise SystemExit("early-stop probe interval and patience must be positive")
    if args.threads <= 0:
        raise SystemExit("--threads must be positive")
    if not RUNNER.is_file():
        raise FileNotFoundError(f"paper runner not found: {RUNNER}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = (
        Path(args.output_root).expanduser()
        if args.output_root
        else REPO / "outputs" / (
            f"tabular_noise_reward_early_stop_{args.dataset}_noise{args.noise_rate}"
            f"_seed{args.seed}_{stamp}"
        )
    ).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to reuse non-empty output root: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    log_path = output_root / "run.log"

    command = [
        sys.executable, str(RUNNER),
        "--dataset", args.dataset,
        "--noise-rate", str(args.noise_rate),
        "--seed", str(args.seed),
        "--model-seed", str(args.model_seed if args.model_seed is not None else args.seed),
        "--output-root", str(output_root),
        "--device", args.device,
        "--strict-paper-protocol",
        "--save-dataset-artifacts",
        "--stage1-selection", "ed2_ilde",
        "--lambda-noise-reduction", str(args.lambda_noise_reduction),
        "--budget-ratio", str(args.budget_ratio),
        "--warmup-epochs", str(args.warmup_epochs),
        "--stage2-steps-per-action", str(args.stage2_steps_per_action),
        "--stage3-steps", str(args.stage3_steps),
        "--use-proxy-reward",
        "--use-differential-training",
        "--exact-eval-interval", "10",
        "--full-retrain-modified-ratio", "0.20",
        "--tabular-epochs", str(args.tabular_epochs),
        "--tabular-batch-size", str(args.tabular_batch_size),
        "--tabular-lr", str(args.tabular_lr),
        "--tabular-hidden-dims", *map(str, args.cleaning_hidden_dims),
        "--final-tabular-hidden-dims", *map(str, args.final_hidden_dims),
        "--selector-correction-heads",
        "--correction-blend", "1.0",
        "--stage3-early-stop",
        "--stage3-early-stop-probe", "periodic_lightweight",
        "--stage3-probe-interval", str(args.stage3_probe_interval),
        "--stage3-min-val-gain", str(args.stage3_min_val_gain),
        "--stage3-low-gain-patience", str(args.stage3_low_gain_patience),
        "--stage3-min-steps", str(args.stage3_min_steps),
    ]
    if args.data_root:
        command.extend(["--data-root", args.data_root])
    if args.path_manifest:
        command.extend(["--path-manifest", args.path_manifest])
    if args.max_samples > 0:
        command.extend(["--max-samples", str(args.max_samples)])

    env = dict(os.environ)
    env.update({
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "OMP_NUM_THREADS": str(args.threads),
        "MKL_NUM_THREADS": str(args.threads),
        "OPENBLAS_NUM_THREADS": str(args.threads),
        "PYTHONUNBUFFERED": "1",
    })
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=str(REPO),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code:
        return return_code

    summary_path = (
        output_root / args.dataset / f"noise_{args.noise_rate}"
        / f"seed_{args.seed}" / "summary.json"
    )
    if not summary_path.is_file():
        raise FileNotFoundError(f"runner finished without summary: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    config_path = summary_path.parent / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    run_arguments = config.get("arguments") or {}
    overall_noise = (summary.get("overall") or {}).get("noise_reward") or {}
    early_stop = summary.get("stage3_early_stop_outcome") or {}
    best_dataset_artifact = summary_path.parent / "best_cleaned_dataset.pkl"

    # Fail loudly if this run fell back to whole-dataset loss estimation or the
    # CLI/config failed to apply the requested selection and early-stop rule.
    expected_noise_sources = {
        "injected_manifest_ids",
        "stage1_ed2_ilde_candidates",
    }
    if overall_noise.get("noise_count_source") not in expected_noise_sources:
        raise RuntimeError(
            "run completed without the requested manifest/detector noise source; "
            f"see {summary_path}"
        )
    if run_arguments.get("stage1_selection") != "ed2_ilde":
        raise RuntimeError(f"Stage-I selector was not ED2/ILDE; see {config_path}")
    model_config = config.get("model") or {}
    if model_config.get("cleaning_hidden_dims") != args.cleaning_hidden_dims:
        raise RuntimeError(f"Cleaning MLP dimensions do not match; see {config_path}")
    if model_config.get("final_hidden_dims") != args.final_hidden_dims:
        raise RuntimeError(f"Final MLP dimensions do not match; see {config_path}")
    if not early_stop.get("enabled"):
        raise RuntimeError(f"Stage-III early stopping is disabled; see {summary_path}")
    if not best_dataset_artifact.is_file():
        raise RuntimeError(
            "best cleaned dataset artifact was not saved; "
            f"see {summary_path.parent}"
        )

    report = {
        "summary_path": str(summary_path),
        "dataset": args.dataset,
        "noise_rate_percent": args.noise_rate,
        "seed": args.seed,
        "stage1_selection": run_arguments.get("stage1_selection"),
        "noise_count_source": overall_noise.get("noise_count_source"),
        "initial_estimated_noisy_count": overall_noise.get(
            "initial_estimated_noisy_count"
        ),
        "stage1_noise_reward_candidates": (summary.get("stage1") or {}).get(
            "noise_reward_candidates"
        ),
        "best_cleaned_dataset_artifact": str(best_dataset_artifact),
        "lambda_noise_reduction": overall_noise.get("lambda_noise_reduction"),
        "cleaning_classifier_hidden_dims": model_config.get("cleaning_hidden_dims"),
        "final_classifier_hidden_dims": model_config.get("final_hidden_dims"),
        "final_model_training_seconds_excluded_from_cleaning": summary.get(
            "final_model_training_seconds_excluded_from_cleaning_time"
        ),
        "cleaning_clock_scope": summary.get("cleaning_clock_scope"),
        "pre_cleaning_setup_seconds": summary.get("pre_cleaning_setup_seconds"),
        "stage3_early_stop": early_stop,
        "test_accuracy": summary.get("test_accuracy"),
        "cleaning_seconds": summary.get("cleaning_seconds_before_final_test"),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
