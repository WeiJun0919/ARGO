#!/usr/bin/env python3
"""Run one Movie ARGO baseline at 5% per-operation budget and 100 steps.

This is a single-case wrapper around the Figure-5(b) budget-sensitivity
implementation. It deliberately reuses that script's governance configuration,
early-stop thresholds, cleaned-artifact selection, reference-set ramp, and fresh
MLP evaluation so the 5% point can be reproduced without running the full
0%-10% sweep.

Examples (run from the project directory)::

    .venv_paper_repro/bin/python run_movie_argo_baseline_5pct_step100.py --seed 61 --early-stop
    .venv_paper_repro/bin/python run_movie_argo_baseline_5pct_step100.py --seed 61 --no-early-stop

By default, each invocation writes to a timestamped output directory. If a
custom --output-root is supplied and already contains the case artifacts, the
reference runner reuses those artifacts; provide a new output root for a fresh
governance run.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path


REPO = Path(__file__).resolve().parent
REFERENCE_SCRIPT = REPO / "run_movie_fig5_budget_sensitivity_seed61_reference_ramp.py"
BUDGET_PERCENT = 5
GOVERNANCE_STEPS = 100
WARMUP_EPOCHS = 20


def load_reference_runner():
    if not REFERENCE_SCRIPT.is_file():
        raise FileNotFoundError(f"Missing reference implementation: {REFERENCE_SCRIPT}")
    spec = importlib.util.spec_from_file_location("movie_fig5_budget_reference", REFERENCE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load reference implementation: {REFERENCE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Movie ARGO with a 5% per-operation sample budget for 100 Stage-III "
            "steps, with an optional Stage-III early-stop switch."
        )
    )
    parser.add_argument("--seed", type=int, default=61,
                        help="Dataset and model seed (default: 61).")
    early = parser.add_mutually_exclusive_group()
    early.add_argument("--early-stop", dest="early_stop", action="store_true",
                       help="Enable Stage-III validation-gated early stopping.")
    early.add_argument("--no-early-stop", dest="early_stop", action="store_false",
                       help="Run the full 100 Stage-III steps (the default).")
    parser.set_defaults(early_stop=False)
    parser.add_argument("--output-root", type=Path, default=None,
                        help="Optional output directory; default is a unique timestamped path under outputs/.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mode = "early_stop" if args.early_stop else "no_early_stop"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = args.output_root or (
        REPO / "outputs" /
        f"movie_argo_baseline_5pct_step100_warmup20_seed{args.seed}_{mode}_{stamp}"
    )

    runner = load_reference_runner()
    # The underlying Figure-5(b) worker reads these module-level experiment
    # settings. Setting them here makes this a one-seed, one-budget baseline.
    runner.SEED = int(args.seed)
    runner.STAGE3_STEPS = GOVERNANCE_STEPS
    runner.OUT = output_root.resolve()

    row = runner.run_case(BUDGET_PERCENT, mode)
    case_dir, summary_path, artifact_path = runner.case_paths(BUDGET_PERCENT, mode)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    config = {
        "dataset": "movie",
        "dataset_seed": int(args.seed),
        "model_seed": int(args.seed),
        "data_source": (
            "/home/extra_home/weijun/official_datasets_20261029/"
            "prepared_seeds_61_65/real_splits/movie"
        ),
        "per_operation_budget_percent": BUDGET_PERCENT,
        "stage3_steps_requested": GOVERNANCE_STEPS,
        "stage1_warmup_epochs": WARMUP_EPOCHS,
        "stage2_steps_per_action": 3,
        "stage1_selection": "ed2_ilde",
        "early_stop_enabled": bool(args.early_stop),
        "early_stop_policy": {
            "probe_interval": 10,
            "minimum_validation_gain": 0.0006,
            "low_gain_patience": 3,
            "minimum_steps": 60,
        },
        "final_mlp": {
            "family": "MLP20",
            "epochs": 9,
            "hidden_dims": [128, 64],
            "batch_size": 256,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "batch_gradient_drop": False,
        },
        "final_mlp_reference_fraction": min(1.0, BUDGET_PERCENT / 4.0),
        "evaluated_artifact": "best_cleaned_dataset.pkl",
        "test_partition_used_during_governance": False,
    }
    result = {
        "config": config,
        "result": row,
        "stage_seconds": summary.get("stage_seconds", {}),
        "stage3_early_stop_outcome": summary.get("stage3_early_stop_outcome", {}),
        "run_summary": str(summary_path),
        "cleaned_dataset": str(artifact_path),
        "run_directory": str(case_dir),
    }

    output_root.resolve().mkdir(parents=True, exist_ok=True)
    result_path = output_root.resolve() / "baseline_result.json"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved result: {result_path}", flush=True)


if __name__ == "__main__":
    main()
