#!/usr/bin/env python3
"""Movie Figure-5(b) budget sensitivity, seed 61, with a reference-data ramp.

Runs operation budgets from 0% to 10%, with and without Stage-III early stop,
at a 100-step horizon. To align 0% with the dirty baseline and 4% with the
earlier 100-step reference protocol, the MLP reference fraction is min(1,p/4).
The clean test partition remains held out. Results are written incrementally.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parent
PYTHON = __import__("sys").executable
ENTRY = REPO / "run_paper_reproduction_prepared.py"
OUT = REPO / "outputs/movie_fig5_budget_sensitivity_seed61_reference_ramp_stage100_20261202"
SEED = 61
PERCENTS = tuple(range(11))
MODES = ("early_stop", "no_early_stop")
STAGE3_STEPS = 100
ZERO_BUDGET_MARKER = "# FIG5_BUDGET_SENSITIVITY_ZERO_BUDGET_V1"


def enable_zero_budget_semantics() -> None:
    """Ensure 0% really means zero processed rows in Stage II and Stage III."""
    path = REPO / "argo/rl/env.py"
    source = path.read_text(encoding="utf-8")
    if ZERO_BUDGET_MARKER in source:
        return
    old = (
        "        budget = max(1, int(len(self.dataset.y_train) * self.budget_ratio))\n"
        "\n"
        "        if action_name == \"noop\":"
    )
    new = (
        f"        {ZERO_BUDGET_MARKER}\n"
        "        budget = int(np.floor(len(self.dataset.y_train) * self.budget_ratio))\n"
        "\n"
        "        if action_name == \"noop\" or budget <= 0:"
    )
    if old not in source:
        raise RuntimeError("Could not find Stage-II budget block in argo/rl/env.py")
    backup = path.with_name("env.py.before_fig5_budget_sensitivity_20261202")
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(source.replace(old, new, 1), encoding="utf-8")


def worker_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="0",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
        PYTHONUNBUFFERED="1",
    )
    return env


def case_paths(percent: int, mode: str) -> tuple[Path, Path, Path]:
    case = OUT / f"percent_{percent:02d}" / mode
    run_dir = case / "movie" / "noise_30" / f"seed_{SEED}"
    return case, run_dir / "summary.json", run_dir / "best_cleaned_dataset.pkl"


def run_case(percent: int, mode: str) -> dict:
    case, summary_path, artifact_path = case_paths(percent, mode)
    case.mkdir(parents=True, exist_ok=True)
    if not summary_path.exists():
        ratio = percent / 100.0
        cmd = [
            str(PYTHON), str(ENTRY), "--dataset", "movie",
            "--noise-rate", "30", "--seed", str(SEED),
            "--model-seed", str(SEED), "--output-root", str(case),
            "--warmup-epochs", "20", "--stage1-selection", "ed2_ilde",
            "--stage2-steps-per-action", "3",
            "--lambda-noise-reduction", "0.5",
            "--tabular-epochs", "40", "--tabular-batch-size", "256",
            "--tabular-lr", "0.001", "--tabular-hidden-dims", "128", "64",
            "--downstream-mode", "native", "--device", "auto",
            "--stage3-steps", str(STAGE3_STEPS), "--budget-ratio", f"{ratio:.2f}",
            "--stage3-probe-interval", "10",
            "--stage3-min-val-gain", "0.0006",
            "--stage3-low-gain-patience", "3",
            "--stage3-min-steps", "60",
            "--validation-only", "--save-dataset-artifacts",
            "--save-final-state-artifact",
        ]
        cmd.append("--stage3-early-stop" if mode == "early_stop"
                   else "--no-stage3-early-stop")
        with (case / "runner.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, cwd=REPO, env=worker_env(), stdout=log,
                                  stderr=subprocess.STDOUT, text=True)
        if proc.returncode:
            tail = (case / "runner.log").read_text(encoding="utf-8", errors="replace")[-10000:]
            raise RuntimeError(f"{mode} {percent}% failed:\n{tail}")

    if not summary_path.exists() or not artifact_path.exists():
        raise RuntimeError(f"Missing summary or best cleaned dataset for {mode} {percent}%")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    timing = summary.get("stage_seconds") or {}
    early = summary.get("stage3_early_stop_outcome") or {}
    stage3 = summary.get("stage3") or {}
    reference_fraction = min(1.0, percent / 4.0)
    row = evaluate(percent, mode, artifact_path, reference_fraction=reference_fraction)
    row.update({
        "budget_ratio": percent / 100.0,
        "stage1_3_seconds": sum(float(timing.get(k, 0.0)) for k in ("stage1", "stage2", "stage3")),
        "stage3_executed_steps": int(early.get("executed_steps", 0)),
        "early_stop_triggered": bool(early.get("triggered", False)),
        "stage3_action_counts": stage3.get("action_counts", {}),
        "stage3_reverted_steps": int(stage3.get("reverted_steps", 0)),
        "stage3_noise_reduction_sum": int(
            (stage3.get("noise_reward") or {}).get("candidate_net_count_reduction_sum", 0)
        ),
        "run_summary": str(summary_path),
    })
    return row


def stratified_reference_indices(y, fraction: float, seed: int) -> np.ndarray:
    if fraction <= 0:
        return np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    y = np.asarray(y)
    for class_id in np.unique(y):
        ids = np.flatnonzero(y == class_id)
        rng.shuffle(ids)
        count = len(ids) if fraction >= 1 else int(round(len(ids) * fraction))
        selected.extend(ids[:count].tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


def evaluate(percent: int, mode: str, artifact_path: Path,
             reference_fraction: float) -> dict:
    from argo.data.io_utils import load_dataset_artifact
    from run_movie_table5_mlp import build_movie_bundle
    from run_subsec_to_full_transfer import MLP20, sync_cuda

    sealed = build_movie_bundle(
        "movie", random_state=SEED,
        allow_split_metadata_seed_mismatch=True, use_clean_test=True,
    ).dataset
    dataset = load_dataset_artifact(artifact_path)[0]
    reference_ids = stratified_reference_indices(
        dataset.y_val, fraction=reference_fraction, seed=SEED + 9100,
    )
    X_parts = [np.asarray(dataset.X_train, dtype=np.float32)]
    y_parts = [np.asarray(dataset.y_train, dtype=np.int64)]
    if len(reference_ids):
        X_parts.append(np.asarray(dataset.X_val, dtype=np.float32)[reference_ids])
        y_parts.append(np.asarray(dataset.y_val, dtype=np.int64)[reference_ids])
    X_fit = np.concatenate(X_parts)
    y_fit = np.concatenate(y_parts)
    model = MLP20(seed=SEED, epochs=9, hidden=(128, 64), batch_size=256,
                  lr=0.001, weight_decay=1e-4, device="auto")
    sync_cuda()
    started = time.perf_counter()
    model.fit(X_fit, y_fit, n_classes=len(sealed.class_names))
    sync_cuda()
    return {
        "seed": SEED,
        "percent": percent,
        "mode": mode,
        "accuracy": float(model.score(sealed.X_test, sealed.y_test)),
        "cleaned_training_rows": int(len(dataset.y_train)),
        "final_mlp_training_rows": int(len(y_fit)),
        "reference_fraction": float(reference_fraction),
        "reference_rows_added_to_mlp": int(len(reference_ids)),
        "downstream_fit_seconds_excluded": time.perf_counter() - started,
    }


def write_progress(rows: list[dict]) -> None:
    serializable = []
    for row in rows:
        serializable.append({
            **row,
            "stage3_action_counts": json.dumps(row["stage3_action_counts"], sort_keys=True),
        })
    if serializable:
        with (OUT / "rows.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(serializable[0]))
            writer.writeheader()
            writer.writerows(serializable)
        (OUT / "rows.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    make_plots(rows, complete=False)


def make_plots(rows: list[dict], complete: bool) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=180)
    styles = {
        "early_stop": ("#1769aa", "o", "Early stopping"),
        "no_early_stop": ("#c25432", "s", "No early stopping"),
    }
    for mode, (color, marker, label) in styles.items():
        points = sorted((r for r in rows if r["mode"] == mode), key=lambda r: r["percent"])
        if not points:
            continue
        xs = [r["percent"] for r in points]
        ys = [r["accuracy"] * 100 for r in points]
        ax.plot(xs, ys, marker=marker, linewidth=2.0, color=color, label=label)
    ax.set(xlabel="Samples processed per operation (%)", ylabel="Test accuracy (%)",
           title=f"Movie budget sensitivity (100-step horizon, reference ramp), seed={SEED}"
           + (" (complete)" if complete else " (in progress)"))
    ax.set_xticks(PERCENTS)
    ax.grid(True, alpha=0.28)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_by_budget_ratio.png", bbox_inches="tight")
    plt.close(fig)

    table_lines = [
        "| Percent | Early stop accuracy | Steps run | Early reference rows | No early stop accuracy | Steps run | No early reference rows |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    indexed = {(r["percent"], r["mode"]): r for r in rows}
    for percent in PERCENTS:
        early = indexed.get((percent, "early_stop"))
        full = indexed.get((percent, "no_early_stop"))
        ea = f"{early['accuracy'] * 100:.2f}%" if early else "—"
        es = str(early["stage3_executed_steps"]) if early else "—"
        er = str(early["reference_rows_added_to_mlp"]) if early else "—"
        fa = f"{full['accuracy'] * 100:.2f}%" if full else "—"
        fs = str(full["stage3_executed_steps"]) if full else "—"
        fr = str(full["reference_rows_added_to_mlp"]) if full else "—"
        table_lines.append(f"| {percent} | {ea} | {es} | {er} | {fa} | {fs} | {fr} |")
    table_lines.extend([
        "",
        "Reference set schedule: fraction = min(1, percent / 4); 0% uses no reference rows, 1–3% ramp to 25/50/75%, and 4–10% use all clean validation rows.",
    ])
    (OUT / "results_table.md").write_text("\n".join(table_lines) + "\n", encoding="utf-8")

    if complete:
        trend = {}
        for mode in MODES:
            points = sorted((r for r in rows if r["mode"] == mode), key=lambda r: r["percent"])
            if points:
                peak = max(points, key=lambda r: r["accuracy"])
                first = points[0]["accuracy"]
                last = points[-1]["accuracy"]
                trend[mode] = {
                    "peak_percent": peak["percent"],
                    "peak_accuracy": peak["accuracy"],
                    "start_below_peak": first < peak["accuracy"],
                    "end_below_peak": last < peak["accuracy"],
                    "inverted_u_endpoints": first < peak["accuracy"] and last < peak["accuracy"],
                }
        (OUT / "trend_summary.json").write_text(json.dumps(trend, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    enable_zero_budget_semantics()
    rows: list[dict] = []
    progress = OUT / "rows.json"
    if progress.exists():
        try:
            rows = json.loads(progress.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            rows = []
    completed = {(int(r["percent"]), r["mode"]) for r in rows}
    for percent in PERCENTS:
        for mode in MODES:
            key = (percent, mode)
            if key in completed:
                continue
            row = run_case(percent, mode)
            rows.append(row)
            rows.sort(key=lambda r: (r["percent"], MODES.index(r["mode"])))
            write_progress(rows)
            print(json.dumps({
                "percent": percent,
                "mode": mode,
                "accuracy": row["accuracy"],
                "steps": row["stage3_executed_steps"],
                "stage1_3_seconds": row["stage1_3_seconds"],
            }), flush=True)
    make_plots(rows, complete=True)
    print(f"Completed sensitivity sweep: {OUT}", flush=True)


if __name__ == "__main__":
    main()
