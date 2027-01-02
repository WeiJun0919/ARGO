#!/usr/bin/env python3
"""Movie-only Table 5 MLP runs on frozen seed splits with train-only reward annotations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
import time
import traceback
from collections import Counter, defaultdict, deque
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT = Path(__file__).resolve().parent
OFFICIAL_ROOT = Path("/home/extra_home/weijun/official_datasets_20261029")
SPLIT_ROOT = OFFICIAL_ROOT / "prepared_seeds_61_65" / "real_splits" / "movie"
CLEAN_ROOT = OFFICIAL_ROOT / "cleanml" / "data" / "Movie" / "inconsistency"
DEFAULT_OUTPUT = PROJECT / "outputs" / "movie_table5_mlp_annotated_seed61_63_20261128"
DEFAULT_SEEDS = (61, 62, 63)
VARIANTS = (
    ("argo", "ARGO", ()),
    ("wo_proxy", "w/o proxy", ("--no-use-proxy-reward",)),
    ("wo_diff", "w/o diff", ("--no-use-differential-training",)),
)
TABULAR_EPOCHS = 10
LAMBDA_NOISE = 0.5
CURRENT_STEP_LOGS = []


def read_table(path):
    # Match pandas' inference used when the prepared split files were written;
    # it preserves NaN representations consistently for source-row matching.
    return pd.read_csv(path).astype(str)


def row_key(row):
    return tuple("" if pd.isna(value) else str(value) for value in row)


def row_counter(frame):
    return Counter(row_key(row) for row in frame.itertuples(index=False, name=None))


def encode_labels(train, validation, test):
    names = sorted(pd.Series(train).astype(str).str.strip().unique().tolist())
    mapping = {name: index for index, name in enumerate(names)}

    def encode(values):
        normalized = pd.Series(values).astype(str).str.strip()
        unknown = sorted(set(normalized) - set(mapping))
        if unknown:
            raise ValueError("Movie split contains labels absent from training: %r" % unknown)
        return normalized.map(mapping).to_numpy(dtype=np.int64)

    return encode(train), encode(validation), encode(test), names


def fit_movie_encoder(train, validation, test, clean_train):
    title_encoder = HashingVectorizer(
        n_features=96, alternate_sign=False, analyzer="char_wb",
        ngram_range=(3, 5), norm="l2",
    )
    try:
        language_encoder = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.float32,
        )
    except TypeError:
        language_encoder = OneHotEncoder(
            handle_unknown="ignore", sparse=False, dtype=np.float32,
        )
    language_encoder.fit(train[["language"]].fillna("<missing>").astype(str))
    from argo.data.paper_registry import _movie_numeric
    train_numeric, medians = _movie_numeric(train)
    scaler = StandardScaler().fit(train_numeric)

    def transform(frame):
        title = title_encoder.transform(frame["title"].fillna("").astype(str)).toarray()
        language = language_encoder.transform(
            frame[["language"]].fillna("<missing>").astype(str)
        )
        numeric, _ = _movie_numeric(frame, medians)
        return np.hstack([title, language, scaler.transform(numeric)]).astype(np.float32)

    X_train, X_val, X_test, X_clean = map(transform, (train, validation, test, clean_train))
    n_language = len(language_encoder.categories_[0])
    names = (
        ["title_hash_%03d" % i for i in range(96)]
        + ["language=" + str(value) for value in language_encoder.categories_[0]]
        + ["budget", "duration", "year", "vote_count", "score"]
    )
    return X_train, X_val, X_test, X_clean, names, n_language


def map_split_rows(train, validation, source, clean_source=None):
    queues = defaultdict(deque)
    for source_id, row in enumerate(source.itertuples(index=False, name=None)):
        queues[row_key(row)].append(source_id)

    def take(frame):
        ids = []
        for row in frame.itertuples(index=False, name=None):
            key = row_key(row)
            if not queues[key]:
                raise ValueError("Prepared Movie split row has no source match: %r" % (key,))
            ids.append(queues[key].popleft())
        return np.asarray(ids, dtype=np.int64)

    train_ids = take(train)
    remaining_ids = np.asarray(
        [source_id for values in queues.values() for source_id in values],
        dtype=np.int64,
    )
    if len(remaining_ids) != len(validation):
        raise ValueError("Movie validation size does not match the train complement.")

    validation_rows = row_counter(validation)
    dirty_holdout = source.iloc[remaining_ids].reset_index(drop=True)
    if validation_rows == row_counter(dirty_holdout):
        return train_ids, remaining_ids, "dirty_holdout"
    if clean_source is not None:
        clean_holdout = clean_source.iloc[remaining_ids].reset_index(drop=True)
        if validation_rows == row_counter(clean_holdout):
            return train_ids, remaining_ids, "clean_holdout"
    raise ValueError(
        "Prepared Movie validation is neither the dirty nor clean counterpart "
        "of the training complement."
    )


def build_movie_bundle(
    dataset_name, data_root=None, path_manifest=None, noise_rate=30,
    max_samples=None, random_state=61, strict_protocol=True, native_features=True,
    allow_split_metadata_seed_mismatch=False, use_clean_test=False,
):
    from argo.data.dataset import TabularDataset
    from argo.data.paper_registry import PaperBundle

    if str(dataset_name).lower() != "movie":
        raise ValueError("This runner only supports Movie.")
    seed = int(random_state)
    split_dir = SPLIT_ROOT / ("seed_%d" % seed)
    if not split_dir.is_dir():
        raise FileNotFoundError("Missing prepared Movie split: %s" % split_dir)

    train = read_table(split_dir / "train.csv")
    validation = read_table(split_dir / "validation.csv")
    test = read_table(split_dir / "test.csv")
    source_dirty = read_table(CLEAN_ROOT / "dirty_train.csv")
    source_clean = read_table(CLEAN_ROOT / "clean_train.csv")
    indicators = pd.read_csv(CLEAN_ROOT / "indicator_clean_train.csv").fillna(False).astype(bool)
    test_source_name = "clean_test.csv" if use_clean_test else "dirty_test.csv"
    source_test = read_table(CLEAN_ROOT / test_source_name)
    if use_clean_test:
        test = source_test.copy()
    split_meta = json.loads((split_dir / "split.json").read_text(encoding="utf-8"))

    metadata_seed = int(split_meta.get("seed", -1))
    split_metadata_seed_mismatch = metadata_seed != seed
    if split_metadata_seed_mismatch and not allow_split_metadata_seed_mismatch:
        raise ValueError("Movie split metadata seed does not match requested seed.")
    if (len(train), len(validation), len(test)) != (5224, 1307, 2798):
        raise ValueError("Unexpected prepared Movie split sizes for seed %d." % seed)
    if len(source_dirty) != len(source_clean) or len(source_dirty) != len(indicators):
        raise ValueError("Movie dirty/clean/indicator training rows are not aligned.")
    if list(source_dirty.columns) != list(source_clean.columns) or list(source_dirty.columns) != list(indicators.columns):
        raise ValueError("Movie clean and indicator schemas differ from dirty_train.")
    if row_counter(test) != row_counter(source_test):
        raise ValueError("Prepared Movie test does not match the sealed dirty_test.")

    train_ids, _, validation_reference_mode = map_split_rows(
        train, validation, source_dirty, clean_source=source_clean,
    )

    # Repeated dirty rows are safe to map only when their annotations/references agree.
    duplicate_reference = {}
    for dirty_row, clean_row, indicator_row in zip(
        source_dirty.itertuples(index=False, name=None),
        source_clean.itertuples(index=False, name=None),
        indicators.itertuples(index=False, name=None),
    ):
        key = row_key(dirty_row)
        ref = (row_key(clean_row), tuple(bool(value) for value in indicator_row))
        if key in duplicate_reference and duplicate_reference[key] != ref:
            raise ValueError("Duplicate Movie rows have ambiguous clean annotations.")
        duplicate_reference[key] = ref

    clean_train = source_clean.iloc[train_ids].reset_index(drop=True)
    train_indicators = indicators.iloc[train_ids].reset_index(drop=True)
    X_train, X_val, X_test, X_clean, feature_names, n_language = fit_movie_encoder(
        train, validation, test, clean_train,
    )
    y_train, y_val, y_test, class_names = encode_labels(
        train["genres"], validation["genres"], test["genres"],
    )
    class_to_id = {name: index for index, name in enumerate(class_names)}
    clean_labels = clean_train["genres"].astype(str).str.strip()
    if set(clean_labels) - set(class_to_id):
        raise ValueError("Clean Movie labels are absent from the training classes.")
    y_train_clean = clean_labels.map(class_to_id).to_numpy(dtype=np.int64)

    label_noise = train_indicators["genres"].to_numpy(dtype=bool)
    feature_cols = [column for column in train_indicators.columns if column != "genres"]
    feature_noise = train_indicators[feature_cols].any(axis=1).to_numpy(dtype=bool)
    if np.any(label_noise & feature_noise):
        raise ValueError("Mixed label/feature noise rows need a multi-type reward tracker.")
    noise_remaining = label_noise | feature_noise
    noise_types = np.full(len(train), "", dtype=object)
    noise_types[feature_noise] = "feature_corruption"
    noise_types[label_noise] = "asymmetric_label"

    feature_mask = np.zeros_like(X_train, dtype=bool)
    lang_start, lang_end = 96, 96 + n_language
    slices = {"title": (0, 96), "language": (lang_start, lang_end)}
    numeric_start = lang_end
    for offset, column in enumerate(("budget", "duration", "year", "vote_count", "score")):
        slices[column] = (numeric_start + offset, numeric_start + offset + 1)
    for column, (start, end) in slices.items():
        if column in train_indicators:
            annotated = train_indicators[column].to_numpy(dtype=bool)
            changed = np.abs(X_train[:, start:end] - X_clean[:, start:end]) > 1e-6
            feature_mask[:, start:end] = annotated[:, None] & changed

    noisy_rows = int(noise_remaining.sum())
    noisy_cells = int(train_indicators.to_numpy(dtype=bool).sum())
    numeric_feature_names = ("budget", "duration", "year", "vote_count", "score")
    repairable_feature_indices = [
        feature_names.index(name) for name in numeric_feature_names
    ]
    audit = {
        "dataset": "movie",
        "protocol": "prepared seeded Movie split; official dirty_test sealed; train-only annotations for reward",
        "noise_source": "real-world CleanML cell annotations on training rows",
        "noise_rate": None,
        "training_source": "official prepared_seeds_61_65 real_splits",
        "train_path": str(split_dir / "train.csv"),
        "validation_path": str(split_dir / "validation.csv"),
        "validation_reference_mode": validation_reference_mode,
        "test_path": str(CLEAN_ROOT / test_source_name),
        "test_reference_mode": "clean" if use_clean_test else "dirty",
        "annotation_train_path": str(CLEAN_ROOT / "indicator_clean_train.csv"),
        "clean_reference_train_path": str(CLEAN_ROOT / "clean_train.csv"),
        "train_rows": len(train),
        "source_train_rows_before_validation_holdout": len(source_dirty),
        "paper_reported_samples": 6530,
        "paper_sample_count_matches_source": len(source_dirty) == 6530,
        "validation_rows": len(validation),
        "test_rows": len(test),
        "split_seed": seed,
        "split_metadata_seed": metadata_seed,
        "split_metadata_seed_mismatch": split_metadata_seed_mismatch,
        "split_policy": split_meta.get("policy"),
        "independent_test_split": True,
        "disjoint_partition_proven": True,
        "noise_training_only": True,
        "test_labels_used_during_cleaning": False,
        "annotated_noisy_training_rows": noisy_rows,
        "annotated_noisy_training_cells": noisy_cells,
        "annotation_used_for": (
            "per-step reward and operation candidate safety gates; "
            "clean reference values are never exposed to selectors"
        ),
        "error_profile": "feature-only; no label corruption in the prepared Movie split",
        "repair_profile": "ED2-guided robust repair on encoded numeric features only",
    }
    dataset = TabularDataset(
        X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test, feature_names=feature_names,
        class_names=class_names, name="movie", modality="tabular",
        metadata={
            "paper_audit": audit,
            "noise_reward_source": "movie_cleanml_indicator_train",
            "train_error_annotations_available": True,
            "feature_only_noise": True,
            "repair_candidate_mask_source": "train_error_annotations_intersect_ed2",
            "repairable_feature_indices": repairable_feature_indices,
            "repairable_feature_names": list(numeric_feature_names),
        },
        label_col="genres", sample_ids_train=train_ids,
        noise_types_train=noise_types, noise_remaining_train=noise_remaining,
        noise_target_y_train=y_train_clean, noise_feature_mask_train=feature_mask,
        noise_reference_X_train=X_clean,
    )
    return PaperBundle(dataset=dataset, audit=audit)


def preflight(seeds):
    rows = []
    for seed in seeds:
        bundle = build_movie_bundle("movie", random_state=seed)
        ds = bundle.dataset
        rows.append({
            "seed": seed,
            "train": len(ds.y_train),
            "validation": len(ds.y_val),
            "test": len(ds.y_test),
            "annotated_noisy_rows": int(np.count_nonzero(ds.noise_remaining_train)),
            "annotated_noisy_cells": bundle.audit["annotated_noisy_training_cells"],
        })
    print(json.dumps({"preflight": "passed", "seeds": rows}, indent=2))


def stats(values):
    values = [float(value) for value in values]
    mean = statistics.fmean(values)
    pop_var = sum((value - mean) ** 2 for value in values) / len(values)
    sample_var = sum((value - mean) ** 2 for value in values) / (len(values) - 1) if len(values) > 1 else 0.0
    return {"mean": mean, "population_variance": pop_var,
            "sample_variance": sample_var, "sample_std": math.sqrt(sample_var)}


def export_cleaned_csv(artifact_path, csv_path):
    from argo.data.io_utils import load_dataset_artifact
    dataset, _ = load_dataset_artifact(artifact_path)
    X = dataset.X_train.toarray() if hasattr(dataset.X_train, "toarray") else np.asarray(dataset.X_train)
    names = list(dataset.feature_names or ["feature_%d" % i for i in range(X.shape[1])])
    frame = pd.DataFrame(X, columns=names)
    if dataset.sample_ids_train is not None:
        frame.insert(0, "source_row_id", np.asarray(dataset.sample_ids_train, dtype=np.int64))
    labels = np.asarray(dataset.y_train, dtype=np.int64)
    frame["label_id"] = labels
    frame["label_name"] = [dataset.class_names[int(value)] for value in labels]
    remaining = getattr(dataset, "noise_remaining_train", None)
    if remaining is not None:
        frame["remaining_annotated_noisy_row"] = np.asarray(remaining, dtype=bool)
    frame.to_csv(csv_path, index=False)
    return int(len(frame)), int(np.count_nonzero(remaining)) if remaining is not None else None


def write_steps(path, rows):
    fields = [
        "step_index", "phase", "action_id", "action_name", "reward",
        "noise_count_before", "noise_count_after", "noise_reduction_count",
        "noise_reduction_ratio", "noise_reward_term", "n_processed",
        "used_proxy", "exact_evaluation", "reverted", "full_retrain_seconds",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_experiments(output_root, seeds):
    import run_paper_reproduction as runner
    global CURRENT_STEP_LOGS

    class AnnotatedMovieARGOEnv(runner.ARGOEnv):
        def __init__(self, *args, **kwargs):
            dataset = args[0] if args else kwargs.get("dataset")
            super().__init__(*args, **kwargs)
            self._movie_phase = "setup"
            self._noise_reward_source = dataset.metadata["noise_reward_source"]

        def step(self, *args, **kwargs):
            # Best-checkpoint restores can change the dataset between stages.
            if self._noise_reward_uses_manifest:
                self._current_noise_count = int(np.count_nonzero(self.dataset.noise_remaining_train))
            result = super().step(*args, **kwargs)
            before, after = result.noise_count_before, result.noise_count_after
            ratio = float(result.noise_reduction_ratio)
            CURRENT_STEP_LOGS.append({
                "step_index": len(CURRENT_STEP_LOGS) + 1,
                "phase": self._movie_phase,
                "action_id": int(result.action_id),
                "action_name": str(result.action_name),
                "reward": float(result.reward),
                "noise_count_before": before,
                "noise_count_after": after,
                "noise_reduction_count": None if before is None or after is None else int(before) - int(after),
                "noise_reduction_ratio": ratio,
                "noise_reward_term": None if before is None else float(LAMBDA_NOISE * ratio),
                "n_processed": int(result.n_processed),
                "used_proxy": bool(result.used_proxy),
                "exact_evaluation": bool(result.exact_evaluation),
                "reverted": bool(result.reverted),
                "full_retrain_seconds": float(result.full_retrain_seconds),
            })
            return result

    class AnnotatedMovieTrainer(runner.ARGOTrainer):
        def refine_selectors_fixed_policy(self, *args, **kwargs):
            self.env._movie_phase = "stage2"
            return super().refine_selectors_fixed_policy(*args, **kwargs)

        def joint_train(self, *args, **kwargs):
            self.env._movie_phase = "stage3"
            return super().joint_train(*args, **kwargs)

    runner.build_paper_bundle = build_movie_bundle
    runner.ARGOEnv = AnnotatedMovieARGOEnv
    runner.ARGOTrainer = AnnotatedMovieTrainer
    output_root.mkdir(parents=True, exist_ok=True)
    log_root = output_root / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    per_run = []
    old_argv = sys.argv[:]
    manifest = {
        "script": str(Path(__file__).resolve()),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "official_splits": str(SPLIT_ROOT),
        "train_annotation": str(CLEAN_ROOT / "indicator_clean_train.csv"),
        "seeds": list(seeds),
        "model": {"family": "TabularMLP", "hidden_dims": [128, 64], "epochs": TABULAR_EPOCHS,
                  "batch_size": 256, "learning_rate": 0.001, "device": "auto"},
        "argo": {"stage1": "ED2/ILDE", "stage1_epochs": 6, "stage2_steps_per_action": 3,
                 "stage3_steps": 100, "stage3_early_stop": False, "budget_ratio": 0.04,
                 "lambda_noise_reduction": LAMBDA_NOISE,
                 "noise_reward_unit": "annotated noisy training rows; normalized per-step delta"},
        "test": "official dirty_test; detached before governance",
        "cleaning_time": "stage1 + stage2 + stage3; final MLP fit excluded",
    }
    (output_root / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8",
    )

    for variant, label, variant_flags in VARIANTS:
        for seed in seeds:
            CURRENT_STEP_LOGS = []
            run_output = output_root / variant
            run_dir = run_output / "movie" / "noise_30" / ("seed_%d" % seed)
            log_path = log_root / ("%s_seed_%d.log" % (variant, seed))
            args = [
                "--dataset", "movie", "--data-root", str(SPLIT_ROOT), "--noise-rate", "30",
                "--seed", str(seed), "--model-seed", str(seed), "--output-root", str(run_output),
                "--warmup-epochs", "6", "--stage1-selection", "ed2_ilde",
                "--stage2-steps-per-action", "3", "--stage3-steps", "100", "--budget-ratio", "0.04",
                "--lambda-noise-reduction", str(LAMBDA_NOISE), "--tabular-epochs", str(TABULAR_EPOCHS),
                "--tabular-batch-size", "256", "--tabular-lr", "0.001",
                "--tabular-hidden-dims", "128", "64", "--downstream-mode", "native", "--device", "auto",
                "--no-stage3-early-stop", "--save-dataset-artifacts",
            ] + list(variant_flags)
            print("[START] %s seed=%d" % (label, seed), flush=True)
            started = time.perf_counter()
            sys.argv = [str(Path(runner.__file__).resolve()), *args]
            try:
                with log_path.open("w", encoding="utf-8") as handle:
                    with redirect_stdout(handle), redirect_stderr(handle):
                        runner.main()
            except Exception:
                traceback.print_exc()
                raise
            finally:
                sys.argv = old_argv

            summary_path = run_dir / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            stage2_reward = summary.get("stage2", {}).get("noise_reward")
            stage3_reward = summary.get("stage3", {}).get("noise_reward")
            for phase, record in (("stage2", stage2_reward), ("stage3", stage3_reward)):
                if not record or int(record.get("initial_estimated_noisy_count", 0)) <= 0:
                    raise RuntimeError("Annotated noise reward was inactive in %s/%s/%d" % (variant, phase, seed))
            if not CURRENT_STEP_LOGS or any(
                row["noise_count_before"] is None or row["noise_count_after"] is None
                for row in CURRENT_STEP_LOGS
            ):
                raise RuntimeError("Missing per-step annotated noise counts in %s seed %d" % (variant, seed))

            step_path = run_dir / "per_step_noise_reward.csv"
            write_steps(step_path, CURRENT_STEP_LOGS)
            artifact_path = run_dir / "best_cleaned_dataset.pkl"
            cleaned_csv = run_dir / "best_cleaned_train_features.csv"
            cleaned_rows, remaining_rows = export_cleaned_csv(artifact_path, cleaned_csv)
            summary["movie_noise_reward_audit"] = {
                "enabled": True,
                "lambda_noise_reduction": LAMBDA_NOISE,
                "source": "CleanML indicator_clean_train.csv mapped to original dirty_train row IDs",
                "unit": "training rows with at least one annotated corrupted cell",
                "term": "lambda_noise_reduction * per-step noisy-row-count delta / initial annotated noisy-row count",
                "stage1_detector_used_in_reward": False,
                "test_annotations_used": False,
                "step_log": str(step_path),
                "step_records": len(CURRENT_STEP_LOGS),
                "stage2": stage2_reward,
                "stage3": stage3_reward,
            }
            summary["movie_cleaned_output"] = {
                "dataset_pickle": str(artifact_path),
                "encoded_training_csv": str(cleaned_csv),
                "encoded_training_rows": cleaned_rows,
                "remaining_annotated_noisy_rows": remaining_rows,
                "final_mlp_fit_seconds_excluded_from_cleaning_time": summary.get(
                    "final_model_training_seconds_excluded_from_cleaning_time"
                ),
            }
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

            stages = summary["stage_seconds"]
            total = sum(float(stages[key]) for key in ("stage1", "stage2", "stage3"))
            row = {
                "variant": variant, "variant_label": label, "seed": seed,
                "accuracy": float(summary["test_accuracy"]),
                "stage1_seconds": float(stages["stage1"]),
                "stage2_seconds": float(stages["stage2"]),
                "stage3_seconds": float(stages["stage3"]),
                "stage1_stage3_seconds": total,
                "final_mlp_fit_seconds_excluded": float(summary.get("final_model_training_seconds_excluded_from_cleaning_time", 0.0)),
                "initial_annotated_noisy_rows": int(stage2_reward["initial_estimated_noisy_count"]),
                "stage2_noise_rows_reduced_net": int(stage2_reward["candidate_net_count_reduction_sum"]),
                "stage3_noise_rows_reduced_net": int(stage3_reward["candidate_net_count_reduction_sum"]),
                "stage2_mean_noise_reduction_ratio": float(stage2_reward["mean_step_reduction_ratio"]),
                "stage3_mean_noise_reduction_ratio": float(stage3_reward["mean_step_reduction_ratio"]),
                "cleaned_dataset_pickle": str(artifact_path),
                "cleaned_training_csv": str(cleaned_csv),
                "per_step_reward_csv": str(step_path),
                "summary_json": str(summary_path),
                "log": str(log_path),
            }
            per_run.append(row)
            print("[DONE] %s seed=%d acc=%.6f stage1-3=%.3fs noise=%d steps=%d wall=%.1fs" % (
                label, seed, row["accuracy"], total, row["initial_annotated_noisy_rows"],
                len(CURRENT_STEP_LOGS), time.perf_counter() - started,
            ), flush=True)

    aggregate = []
    for variant, label, _ in VARIANTS:
        rows = [row for row in per_run if row["variant"] == variant]
        aggregate.append({
            "variant": variant,
            "variant_label": label,
            "seeds": [row["seed"] for row in rows],
            "accuracy": stats([row["accuracy"] for row in rows]),
            "stage1_stage3_seconds": stats([row["stage1_stage3_seconds"] for row in rows]),
            "stage1_seconds": stats([row["stage1_seconds"] for row in rows]),
            "stage2_seconds": stats([row["stage2_seconds"] for row in rows]),
            "stage3_seconds": stats([row["stage3_seconds"] for row in rows]),
            "final_mlp_fit_seconds_excluded": stats([row["final_mlp_fit_seconds_excluded"] for row in rows]),
        })

    (output_root / "aggregate_summary.json").write_text(
        json.dumps({"per_seed": per_run, "aggregate": aggregate, "manifest": manifest}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (output_root / "per_seed_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_run[0]))
        writer.writeheader()
        writer.writerows(per_run)
    fields = [
        "variant", "variant_label", "seeds", "accuracy_mean", "accuracy_sample_variance",
        "accuracy_population_variance", "accuracy_sample_std", "stage1_stage3_seconds_mean",
        "stage1_stage3_seconds_sample_variance", "stage1_stage3_seconds_population_variance",
        "stage1_stage3_seconds_sample_std", "stage1_seconds_mean", "stage2_seconds_mean", "stage3_seconds_mean",
    ]
    with (output_root / "aggregate_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in aggregate:
            acc, seconds = row["accuracy"], row["stage1_stage3_seconds"]
            writer.writerow({
                "variant": row["variant"], "variant_label": row["variant_label"],
                "seeds": ",".join(map(str, row["seeds"])),
                "accuracy_mean": acc["mean"], "accuracy_sample_variance": acc["sample_variance"],
                "accuracy_population_variance": acc["population_variance"], "accuracy_sample_std": acc["sample_std"],
                "stage1_stage3_seconds_mean": seconds["mean"],
                "stage1_stage3_seconds_sample_variance": seconds["sample_variance"],
                "stage1_stage3_seconds_population_variance": seconds["population_variance"],
                "stage1_stage3_seconds_sample_std": seconds["sample_std"],
                "stage1_seconds_mean": row["stage1_seconds"]["mean"],
                "stage2_seconds_mean": row["stage2_seconds"]["mean"],
                "stage3_seconds_mean": row["stage3_seconds"]["mean"],
            })
    lines = [
        "# Movie Table 5 MLP experiment", "",
        "Official prepared Movie splits, seeds 61-63; training annotations drive the per-step noise reward.",
        "TabularMLP (128, 64), 10 epochs. Stage III runs the full 100 steps.",
        "Time is Stage 1 + Stage 2 + Stage 3; Stage 1 includes ED2/ILDE detection; final MLP fit is excluded.",
        "",
        "| Variant | Accuracy mean +/- sample SD | Accuracy sample variance | Stage 1-3 seconds mean +/- sample SD | Time sample variance (s^2) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        acc, seconds = row["accuracy"], row["stage1_stage3_seconds"]
        lines.append("| %s | %.6f +/- %.6f | %.8f | %.3f +/- %.3f | %.6f |" % (
            row["variant_label"], acc["mean"], acc["sample_std"], acc["sample_variance"],
            seconds["mean"], seconds["sample_std"], seconds["sample_variance"],
        ))
    lines.extend(["", "Per-seed cleaned artifacts and step logs are indexed in aggregate_summary.json and per_seed_results.csv."])
    (output_root / "table5_mlp_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[COMPLETE] %s" % (output_root / "table5_mlp_results.md"), flush=True)


def main():
    """Route this legacy entry point to the corrected prepared-split suite."""
    import run_movie_corrected_ablations as corrected
    if "--suite" not in sys.argv:
        sys.argv[1:1] = ["--suite", "efficiency"]
    corrected.main()


if __name__ == "__main__":
    main()
