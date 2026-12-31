#!/usr/bin/env python3
"""Prepare the paper-scale Iranian Churn and Smart Factory experiments.

The ARGO paper uses a deterministic 70/10/20 train/validation/test split for
datasets without an official split and injects corruption into training data
only.  For the two tabular Figure-3 datasets all six applicable corruption
families receive an equal share of the requested overall rate.  Corrupted row
sets are disjoint so that the requested rate has an unambiguous denominator.

The script records source hashes, split-index hashes, every injected event and
the generated-file hashes.  The clean training source is retained for auditing
and for independently trained reference checkpoints, but must never be passed
to the ARGO governance loop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split


SEED = 42
RATES = (10, 20, 30, 40, 50)
NOISE_TYPES = (
    "missing",
    "categorical_anomaly",
    "numeric_outlier",
    "fd_violation",
    "class_imbalance",
    "asymmetric_label",
)


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    label: str
    categorical: tuple[str, ...]
    numeric: tuple[str, ...]
    fd: tuple[str, str]
    asymmetric_from: str
    asymmetric_to: str
    paper_train_rows: int
    citation: str


IRANIAN_COLUMNS = {
    "Call  Failure": "Call Failure",
    "Subscription  Length": "Subscription Length",
    "Charge  Amount": "Charge Amount",
}

CONFIGS = {
    "iranian_churn": DatasetConfig(
        name="iranian_churn",
        label="Churn",
        categorical=("Complains", "Charge Amount", "Age Group", "Tariff Plan", "Status"),
        numeric=(
            "Call Failure", "Subscription Length", "Seconds of Use",
            "Frequency of use", "Frequency of SMS", "Distinct Called Numbers",
            "Age", "Customer Value",
        ),
        # Age deterministically determines the published ordinal Age Group.
        fd=("Age", "Age Group"),
        # The paper specifies asymmetric noise but not its direction.  Use the
        # majority class as the source so the 50% overall setting can keep all
        # six allocated row sets disjoint after minority-class removal.
        asymmetric_from="0",
        asymmetric_to="1",
        paper_train_rows=2205,
        citation="UCI Iranian Churn, DOI 10.24432/C5JW3Z",
    ),
    "smart_factory": DatasetConfig(
        name="smart_factory",
        label="labels",
        categorical=(
            "o_w_blo_voltage", "o_w_bhl_voltage", "o_w_bhr_voltage",
            "o_w_bru_voltage", "o_w_hr_voltage", "o_w_hl_voltage",
        ),
        numeric=(
            "i_w_blo_weg", "o_w_blo_power", "i_w_bhl_weg", "o_w_bhl_power",
            "i_w_bhr_weg", "o_w_bhr_power", "i_w_bru_weg", "o_w_bru_power",
            "i_w_hr_weg", "o_w_hr_power", "i_w_hl_weg", "o_w_hl_power",
        ),
        fd=("o_w_blo_power", "o_w_blo_voltage"),
        asymmetric_from="1",
        asymmetric_to="0",
        paper_train_rows=16552,
        citation="ARGO_Full Table 2 Smart Factory source",
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_indices(values: np.ndarray) -> str:
    values = np.ascontiguousarray(values, dtype=np.int64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def read_source(
    path: Path,
    config: DatasetConfig,
    categorical_storage: str = "native",
) -> pd.DataFrame:
    frame = pd.read_csv(path).rename(columns=IRANIAN_COLUMNS).reset_index(drop=True)
    expected = set((config.label, *config.categorical, *config.numeric))
    missing = sorted(expected - set(frame.columns))
    if missing:
        raise ValueError(f"{config.name} source is missing columns: {missing}")
    frame = frame[[*config.categorical, *config.numeric, config.label]].copy()
    if categorical_storage == "string":
        for column in config.categorical:
            frame[column] = frame[column].map(
                lambda value: None if pd.isna(value) else f"C:{value}"
            )
    elif categorical_storage != "native":
        raise ValueError(f"unsupported categorical storage: {categorical_storage}")
    return frame


def frozen_split(
    frame: pd.DataFrame, config: DatasetConfig, seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    rows = np.arange(len(frame), dtype=np.int64)
    train_rows, holdout_rows = train_test_split(
        rows,
        train_size=config.paper_train_rows,
        random_state=seed,
        stratify=frame[config.label].astype(str),
    )
    validation_rows = int(round(len(frame) * 0.10))
    valid_rows, test_rows = train_test_split(
        holdout_rows,
        train_size=validation_rows,
        random_state=seed,
        stratify=frame.iloc[holdout_rows][config.label].astype(str),
    )
    train = frame.iloc[train_rows].reset_index(drop=True)
    validation = frame.iloc[valid_rows].reset_index(drop=True)
    test = frame.iloc[test_rows].reset_index(drop=True)
    audit = {
        "source_rows": int(len(frame)),
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "paper_reported_train_rows": config.paper_train_rows,
        "paper_train_count_matches": int(len(train)) == config.paper_train_rows,
        "split": "stratified 70/10/20 with the paper Table-2 train count fixed exactly",
        "split_index_sha256": {
            "train": sha256_indices(train_rows),
            "validation": sha256_indices(valid_rows),
            "test": sha256_indices(test_rows),
        },
    }
    return train, validation, test, audit


def allocate(total: int) -> dict[str, int]:
    base, remainder = divmod(total, len(NOISE_TYPES))
    return {
        kind: base + int(position < remainder)
        for position, kind in enumerate(NOISE_TYPES)
    }


def choose_disjoint(
    candidates: np.ndarray,
    count: int,
    used: set[int],
    rng: np.random.Generator,
) -> np.ndarray:
    available = np.asarray(
        [int(row) for row in candidates if int(row) not in used], dtype=int,
    )
    if len(available) < count:
        raise ValueError(f"need {count} disjoint rows but only {len(available)} are eligible")
    chosen = np.sort(rng.choice(available, size=count, replace=False))
    used.update(int(row) for row in chosen)
    return chosen


def inject(
    clean: pd.DataFrame,
    config: DatasetConfig,
    rate: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    dirty = clean.copy()
    total = int(round(len(clean) * rate / 100.0))
    quotas = allocate(total)
    used: set[int] = set()
    events: list[dict[str, Any]] = []
    all_rows = np.arange(len(clean), dtype=int)

    def record(row: int, kind: str, column: str, old: Any, new: Any, action="modify"):
        events.append({
            "original_row_id": int(row),
            "noise_type": kind,
            "column": column,
            "old_value": old,
            "new_value": new,
            "action": action,
        })

    labels = clean[config.label].astype(str)
    majority = str(labels.value_counts().index[0])
    minority_rows = np.flatnonzero((labels != majority).to_numpy())
    planned_drop = choose_disjoint(
        minority_rows, quotas["class_imbalance"], used, rng,
    )
    asymmetric_rows = np.flatnonzero(
        (labels == config.asymmetric_from).to_numpy()
    )
    planned_flip = choose_disjoint(
        asymmetric_rows, quotas["asymmetric_label"], used, rng,
    )

    rows = choose_disjoint(all_rows, quotas["missing"], used, rng)
    feature_columns = [*config.categorical, *config.numeric]
    for row in rows:
        column = str(rng.choice(feature_columns))
        old = dirty.at[row, column]
        dirty.at[row, column] = np.nan
        record(row, "missing", column, old, np.nan)

    rows = choose_disjoint(all_rows, quotas["categorical_anomaly"], used, rng)
    category_domains = {
        column: clean[column].dropna().drop_duplicates().tolist()
        for column in config.categorical
    }
    for row in rows:
        column = str(rng.choice(config.categorical))
        old = dirty.at[row, column]
        alternatives = [value for value in category_domains[column] if str(value) != str(old)]
        new = alternatives[int(rng.integers(0, len(alternatives)))]
        dirty.at[row, column] = new
        record(row, "categorical_anomaly", column, old, new)

    rows = choose_disjoint(all_rows, quotas["numeric_outlier"], used, rng)
    numeric_stats = {}
    for column in config.numeric:
        values = pd.to_numeric(clean[column], errors="coerce")
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = float(q3 - q1)
        scale = iqr if math.isfinite(iqr) and iqr > 0 else max(float(values.std()), 1.0)
        numeric_stats[column] = (float(q1), float(q3), scale)
    for row in rows:
        column = str(rng.choice(config.numeric))
        q1, q3, scale = numeric_stats[column]
        old = dirty.at[row, column]
        if rng.random() < 0.5:
            new = q1 - float(rng.uniform(8.0, 12.0)) * scale
        else:
            new = q3 + float(rng.uniform(8.0, 12.0)) * scale
        dirty.at[row, column] = new
        record(row, "numeric_outlier", column, old, new)

    determinant, dependent = config.fd
    eligible = np.flatnonzero(clean[[determinant, dependent]].notna().all(axis=1).to_numpy())
    rows = choose_disjoint(eligible, quotas["fd_violation"], used, rng)
    dependent_domain = clean[dependent].dropna().drop_duplicates().tolist()
    for row in rows:
        old = dirty.at[row, dependent]
        alternatives = [value for value in dependent_domain if str(value) != str(old)]
        new = alternatives[int(rng.integers(0, len(alternatives)))]
        dirty.at[row, dependent] = new
        record(row, "fd_violation", dependent, old, new)

    for row in planned_drop:
        record(row, "class_imbalance", config.label, dirty.at[row, config.label], "<DROPPED>", "drop")
    for row in planned_flip:
        old = dirty.at[row, config.label]
        new: Any = int(config.asymmetric_to) if pd.api.types.is_numeric_dtype(clean[config.label]) else config.asymmetric_to
        dirty.at[row, config.label] = new
        record(row, "asymmetric_label", config.label, old, new)

    dirty = dirty.drop(index=planned_drop).reset_index(drop=True)
    manifest = pd.DataFrame(events).sort_values(["noise_type", "original_row_id"]).reset_index(drop=True)
    report = {
        "dataset": config.name,
        "seed": seed,
        "requested_noise_rate_percent": rate,
        "noise_denominator_rows": int(len(clean)),
        "requested_corrupted_rows": total,
        "active_noise_types": list(NOISE_TYPES),
        "allocation": quotas,
        "realised": dict(Counter(manifest["noise_type"])),
        "rows_before_corruption": int(len(clean)),
        "rows_after_class_imbalance_drop": int(len(dirty)),
        "all_corrupted_rows_disjoint": len(used) == len(manifest),
        "categorical_columns": list(config.categorical),
        "numeric_columns": list(config.numeric),
        "functional_dependency": list(config.fd),
        "asymmetric_label_mapping": {
            config.asymmetric_from: config.asymmetric_to,
        },
        "test_or_validation_labels_used_to_choose_corruptions": False,
    }
    return dirty, manifest, report


def prepare_one(
    source: Path,
    output_root: Path,
    config: DatasetConfig,
    seed: int,
    categorical_storage: str,
) -> dict[str, Any]:
    frame = read_source(source, config, categorical_storage)
    train, validation, test, split_audit = frozen_split(frame, config, seed)
    root = output_root / config.name
    root.mkdir(parents=True, exist_ok=True)
    train_path = root / "train_clean_pool.csv"
    validation_path = root / "validation_clean.csv"
    test_path = root / "test_reference.csv"
    train.to_csv(train_path, index=False)
    validation.to_csv(validation_path, index=False)
    test.to_csv(test_path, index=False)

    rate_reports = {}
    for rate in RATES:
        dirty, manifest, report = inject(train, config, rate, seed)
        rate_root = root / f"noise_{rate}"
        rate_root.mkdir(parents=True, exist_ok=True)
        dirty_path = rate_root / "train_dirty.csv"
        clean_path = rate_root / "train_clean_source.csv"
        manifest_path = rate_root / "noise_manifest.csv"
        dirty.to_csv(dirty_path, index=False)
        train.to_csv(clean_path, index=False)
        manifest.to_csv(manifest_path, index=False)
        report["sha256"] = {
            "train_dirty": sha256_file(dirty_path),
            "train_clean_source": sha256_file(clean_path),
            "noise_manifest": sha256_file(manifest_path),
        }
        write_json(rate_root / "generation_report.json", report)
        rate_reports[str(rate)] = report

    protocol = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": config.name,
        "citation": config.citation,
        "seed": seed,
        "source": {
            "path": str(source.resolve()),
            "bytes": int(source.stat().st_size),
            "sha256": sha256_file(source),
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "split_audit": split_audit,
        "clean_split_sha256": {
            "train": sha256_file(train_path),
            "validation": sha256_file(validation_path),
            "test": sha256_file(test_path),
        },
        "noise_policy": "overall rate equally allocated over six applicable types; disjoint rows; training only",
        "categorical_storage": categorical_storage,
        "test_labels_used_during_generation_or_cleaning": False,
        "clean_training_source_policy": "audit/reference-checkpoint only; never passed to ARGO governance",
        "rates": rate_reports,
    }
    write_json(root / "PROTOCOL.json", protocol)
    return protocol


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iranian-source", type=Path, required=True)
    parser.add_argument("--smart-source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--categorical-storage",
        choices=("native", "string"),
        default="native",
        help=(
            "Keep integer-coded categories numeric by default. The legacy string mode "
            "forces one-hot expansion and is retained only to reproduce earlier drafts."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    protocols = {
        "iranian_churn": prepare_one(
            args.iranian_source, args.output_root, CONFIGS["iranian_churn"], args.seed,
            args.categorical_storage,
        ),
        "smart_factory": prepare_one(
            args.smart_source, args.output_root, CONFIGS["smart_factory"], args.seed,
            args.categorical_storage,
        ),
    }
    summary = {
        "schema_version": 1,
        "seed": args.seed,
        "categorical_storage": args.categorical_storage,
        "datasets": {
            name: {
                "root": str((args.output_root / name).resolve()),
                "rows": protocol["split_audit"],
                "protocol_sha256": sha256_file(args.output_root / name / "PROTOCOL.json"),
            }
            for name, protocol in protocols.items()
        },
    }
    write_json(args.output_root / "SUMMARY.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
