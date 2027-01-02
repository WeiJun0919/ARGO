#!/usr/bin/env python3
"""Corrected Movie ablations on prepared_seeds_61_65.

Both suites use the same frozen prepared split, ARGO settings, MLP20 evaluator,
and Stage-I--III timing boundary.  The sealed prepared test split is loaded only
after the cleaning artifact has been frozen.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
PYTHON = __import__("sys").executable
SEEDS = (61, 62, 63)

SUITES = {
    "efficiency": {
        "argo": ("ARGO", []),
        "wo_proxy": ("w/o proxy", ["--no-use-proxy-reward"]),
        "wo_diff": ("w/o diff", ["--no-use-differential-training"]),
    },
    "components": {
        "argo": ("ARGO", []),
        "wo_hierarchy": ("w/o Hierarchy", ["--flat-joint-policy"]),
        "wo_s_g": ("w/o s^g", ["--ablate-state", "s_g"]),
        "wo_s_o": ("w/o s^o", ["--ablate-state", "s_o"]),
        "wo_s_h": ("w/o s^h", ["--ablate-state", "s_h"]),
        "wo_s_delta": ("w/o s^Delta", ["--ablate-state", "s_delta"]),
        "wo_stage_i": ("w/o Stage I", ["--skip-stage1-warmup"]),
        "wo_stage_ii": ("w/o Stage II", ["--stage2-steps-per-action", "0"]),
        "wo_human": ("w/o Human", []),
    },
}


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(temporary, path)


def expected_output(suite, output_root, variant, seed):
    case = Path(output_root) / "cases" / variant / ("seed_%d" % seed)
    runner_root = case / "runner"
    run_dir = runner_root / "movie" / "noise_30" / ("seed_%d" % seed)
    return case, runner_root, run_dir


def validate_effective_ablation(variant, summary):
    arguments = summary.get("run_config", {}).get("arguments", {})
    stage1 = summary.get("stage1", {})
    stage3 = summary.get("stage3", {})
    checks = {
        "prepared_train_rows": summary.get("data_audit", {}).get("train_rows") == 5224,
        "prepared_validation_rows": summary.get("data_audit", {}).get("validation_rows") == 1307,
        "prepared_test_rows": summary.get("data_audit", {}).get("test_rows") == 2798,
        "model_seed_matches_data_seed": summary.get("model_seed") == summary.get("seed"),
        "cleaning_mlp_epochs_40": arguments.get("tabular_epochs") == 40,
        "stage3_early_stop_enabled": arguments.get("stage3_early_stop") is True,
        "lambda_noise_reduction_0_5": arguments.get("lambda_noise_reduction") == 0.5,
    }
    if variant == "wo_proxy":
        checks["proxy_disabled"] = arguments.get("use_proxy_reward") is False
        checks["proxy_used_steps_zero"] = int(stage3.get("proxy_used_steps", 0)) == 0
    if variant == "argo":
        # A proxy ablation is meaningful only when the full ARGO path actually
        # uses proxy predictions during Stage III.
        checks["proxy_enabled"] = arguments.get("use_proxy_reward") is True
        checks["proxy_used_in_stage3"] = int(stage3.get("proxy_used_steps", 0)) > 0
    if variant == "wo_diff":
        checks["differential_disabled"] = arguments.get("use_differential_training") is False
        checks["differential_inactive_in_stage1"] = not bool(
            stage1.get("differential_training", {}).get("enabled", False)
        )
    if variant == "wo_hierarchy":
        checks["flat_joint_policy_enabled"] = arguments.get("flat_joint_policy") is True
    state_map = {
        "wo_s_g": "s_g", "wo_s_o": "s_o", "wo_s_h": "s_h", "wo_s_delta": "s_delta",
    }
    if variant in state_map:
        checks["requested_state_component_removed"] = state_map[variant] in (arguments.get("ablate_state") or [])
    if variant == "wo_stage_i":
        checks["stage1_selector_warmup_skipped"] = (
            stage1.get("warmed_selectors") == []
            and stage1.get("ilde_results", {}).get("selector_warmup_ablation", {}).get("selector_training_epochs") == 0
        )
    if variant == "wo_stage_ii":
        checks["stage2_steps_zero"] = arguments.get("stage2_steps_per_action") == 0
    if variant == "wo_human":
        checks["human_feedback_disabled"] = arguments.get("human_feedback") is False
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError("effective ablation validation failed: %s" % ", ".join(failed))
    return checks


def run_case(suite, variant, seed, output_root):
    import run_paper_reproduction as runner
    from run_movie_table5_mlp import SPLIT_ROOT, build_movie_bundle
    from run_subsec_to_full_transfer import MLP20, save_cleaned_outputs, sync_cuda

    label, flags = SUITES[suite][variant]
    case, runner_root, run_dir = expected_output(suite, output_root, variant, seed)
    case.mkdir(parents=True, exist_ok=True)
    runner.build_paper_bundle = build_movie_bundle
    old_argv = sys.argv[:]
    cli = [
        "--dataset", "movie",
        "--data-root", str(SPLIT_ROOT),
        "--noise-rate", "30",
        "--seed", str(seed),
        "--model-seed", str(seed),
        "--output-root", str(runner_root),
        "--warmup-epochs", "6",
        "--stage1-selection", "ed2_ilde",
        "--stage2-steps-per-action", "3",
        "--stage3-steps", "100",
        "--budget-ratio", "0.04",
        "--lambda-noise-reduction", "0.5",
        "--tabular-epochs", "40",
        "--tabular-batch-size", "256",
        "--tabular-lr", "0.001",
        "--tabular-hidden-dims", "128", "64",
        "--downstream-mode", "native",
        "--device", "auto",
        "--stage3-early-stop",
        "--save-dataset-artifacts",
        *flags,
    ]
    summary_path = run_dir / "summary.json"
    artifact = run_dir / "best_cleaned_dataset.pkl"
    started = time.perf_counter()
    # A case can be resumed after cleaning when only the excluded MLP20
    # evaluation failed.  Never repeat the expensive Stage I--III work when
    # both audited outputs are already complete.
    if not (summary_path.is_file() and artifact.is_file()):
        try:
            sys.argv = [str(REPO / "run_paper_reproduction.py"), *cli]
            runner.main()
        finally:
            sys.argv = old_argv
    else:
        print("[REUSE CLEANING] %s seed=%d" % (variant, seed), flush=True)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    checks = validate_effective_ablation(variant, summary)
    with artifact.open("rb") as handle:
        payload = pickle.load(handle)
    # Current ARGO artifacts wrap the dataset with audit metadata; older
    # artifacts stored the dataset object directly.
    cleaned = payload["dataset"] if isinstance(payload, dict) and "dataset" in payload else payload
    sealed = build_movie_bundle("movie", random_state=seed).dataset
    evaluator = MLP20(
        seed=seed, epochs=20, hidden=(128, 64), batch_size=256,
        lr=0.001, weight_decay=1e-4, device="auto",
    )
    sync_cuda()
    fit_started = time.perf_counter()
    evaluator.fit(cleaned.X_train, cleaned.y_train, n_classes=len(cleaned.class_names))
    sync_cuda()
    mlp_seconds = time.perf_counter() - fit_started
    accuracy = float(evaluator.score(sealed.X_test, sealed.y_test))
    validation_accuracy = float(evaluator.score(cleaned.X_val, cleaned.y_val))
    stages = summary["stage_seconds"]
    stage123 = sum(float(stages[name]) for name in ("stage1", "stage2", "stage3"))
    cleaned_output = save_cleaned_outputs(cleaned, case / "cleaned_output", {
        "artifact_type": "corrected_movie_ablation_cleaned",
        "suite": suite, "variant": variant, "seed": seed,
    })
    result = {
        "suite": suite,
        "variant": variant,
        "variant_label": label,
        "seed": int(seed),
        "accuracy": accuracy,
        "validation_accuracy": validation_accuracy,
        "stage1_seconds_including_error_detection": float(stages["stage1"]),
        "stage2_seconds": float(stages["stage2"]),
        "stage3_seconds": float(stages["stage3"]),
        "stage1_stage3_seconds": float(stage123),
        "stage3_proxy_used_steps": int(summary.get("stage3", {}).get("proxy_used_steps", 0)),
        "stage3_real_eval_steps": int(summary.get("stage3", {}).get("real_eval_steps", 0)),
        "final_mlp20_fit_seconds_excluded": float(mlp_seconds),
        "wall_seconds": float(time.perf_counter() - started),
        "prepared_split": {
            "root": str(SPLIT_ROOT), "train_rows": 5224,
            "validation_rows": 1307, "test_rows": 2798,
        },
        "effective_ablation_checks": checks,
        "cleaned_dataset": str(cleaned_output),
        "runner_summary": str(summary_path),
        "runner_artifact": str(artifact),
        "command_arguments": cli,
    }
    dump_json(case / "result.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def sample_stats(values):
    values = [float(value) for value in values]
    return {
        "mean": statistics.fmean(values),
        "sample_variance": statistics.variance(values) if len(values) > 1 else 0.0,
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def aggregate(suite, output_root, variants, seeds):
    results = []
    for variant in variants:
        for seed in seeds:
            case, _, _ = expected_output(suite, output_root, variant, seed)
            path = case / "result.json"
            if path.is_file():
                results.append(json.loads(path.read_text(encoding="utf-8")))
    results.sort(key=lambda row: (variants.index(row["variant"]), row["seed"]))
    per_seed_fields = [
        "suite", "variant", "variant_label", "seed", "accuracy", "validation_accuracy",
        "stage1_seconds_including_error_detection", "stage2_seconds", "stage3_seconds",
        "stage1_stage3_seconds", "final_mlp20_fit_seconds_excluded",
        "cleaned_dataset", "runner_summary",
    ]
    with (Path(output_root) / "per_seed_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=per_seed_fields)
        writer.writeheader()
        writer.writerows([{key: row.get(key) for key in per_seed_fields} for row in results])
    rows = []
    for variant in variants:
        group = [row for row in results if row["variant"] == variant]
        if not group:
            continue
        accuracy = sample_stats([row["accuracy"] for row in group])
        timing = sample_stats([row["stage1_stage3_seconds"] for row in group])
        rows.append({
            "variant": variant,
            "variant_label": SUITES[suite][variant][0],
            "seeds": ",".join(str(row["seed"]) for row in group),
            "n": len(group),
            "accuracy_mean": accuracy["mean"],
            "accuracy_sample_std": accuracy["sample_std"],
            "accuracy_sample_variance": accuracy["sample_variance"],
            "time_mean_seconds": timing["mean"],
            "time_sample_std_seconds": timing["sample_std"],
            "time_sample_variance_seconds2": timing["sample_variance"],
        })
    fields = list(rows[0]) if rows else ["variant"]
    with (Path(output_root) / "aggregate_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    dump_json(Path(output_root) / "aggregate_results.json", rows)
    return rows


def run_driver(args):
    variants = args.variants or list(SUITES[args.suite])
    unknown = [name for name in variants if name not in SUITES[args.suite]]
    if unknown:
        raise SystemExit("unknown variants for %s: %s" % (args.suite, unknown))
    output_root = Path(args.output_root or (
        REPO / "outputs" / ("movie_corrected_%s_ablation_seed61_63_20261129" % args.suite)
    )).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    dump_json(output_root / "protocol.json", {
        "suite": args.suite,
        "prepared_split_root": "/home/extra_home/weijun/official_datasets_20261029/prepared_seeds_61_65/real_splits/movie",
        "seeds": args.seeds,
        "variants": {name: {"label": SUITES[args.suite][name][0], "flags": SUITES[args.suite][name][1]} for name in variants},
        "cleaning_model": "TabularMLP (128,64), 40 epochs",
        "final_evaluator": "fresh MLP (128,64), 20 epochs",
        "stage3_early_stop": True,
        "lambda_noise_reduction": 0.5,
        "time": "Stage I + Stage II + Stage III; Stage I includes error detection; final MLP20 excluded",
    })
    jobs = [(variant, int(seed)) for variant in variants for seed in args.seeds]
    devices = [item.strip() for item in args.gpus.split(",") if item.strip()]
    workers = min(len(devices), max(1, int(args.workers)), len(jobs))
    groups = [jobs[index::workers] for index in range(workers)]
    logs = output_root / "logs"
    logs.mkdir(exist_ok=True)

    def worker(index, assigned):
        device = devices[index]
        for variant, seed in assigned:
            case, _, _ = expected_output(args.suite, output_root, variant, seed)
            result_path = case / "result.json"
            if args.resume and result_path.is_file():
                print("[REUSE] %s seed=%d" % (variant, seed), flush=True)
                continue
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = device
            env["PYTHONUNBUFFERED"] = "1"
            env["OMP_NUM_THREADS"] = str(args.threads)
            env["MKL_NUM_THREADS"] = str(args.threads)
            command = [
                str(PYTHON), str(Path(__file__).resolve()), "--case-worker",
                "--suite", args.suite, "--variant", variant, "--seed", str(seed),
                "--output-root", str(output_root),
            ]
            log_path = logs / ("%s_seed%d.log" % (variant, seed))
            print("[START] %s seed=%d GPU=%s" % (variant, seed, device), flush=True)
            with log_path.open("w", encoding="utf-8") as log:
                completed = subprocess.run(command, cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode != 0:
                raise RuntimeError("case failed: %s seed=%d; see %s" % (variant, seed, log_path))
            aggregate(args.suite, output_root, variants, args.seeds)
            print("[DONE] %s seed=%d" % (variant, seed), flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, index, group) for index, group in enumerate(groups)]
        for future in futures:
            future.result()
    rows = aggregate(args.suite, output_root, variants, args.seeds)
    print(json.dumps(rows, indent=2, ensure_ascii=False))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=sorted(SUITES), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--gpus", default="0,1,2")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output-root")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--case-worker", action="store_true")
    parser.add_argument("--variant")
    parser.add_argument("--seed", type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.case_worker:
        if not args.variant or args.seed is None or not args.output_root:
            raise SystemExit("case worker requires --variant, --seed and --output-root")
        run_case(args.suite, args.variant, args.seed, args.output_root)
    else:
        run_driver(args)


if __name__ == "__main__":
    main()
