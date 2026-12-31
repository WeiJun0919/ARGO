"""Prepare paper-compatible AG News and TREC splits with two noise types.

Only training rows are corrupted.  The total budget is divided as evenly as
possible between class-dependent downsampling and asymmetric cyclic label
noise.  Validation and official test labels remain untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_agnews(train_path: Path, test_path: Path, seed: int):
    train = pd.read_csv(train_path)
    if not {"text", "label"}.issubset(train.columns):
        raise ValueError("AG News prepared train source must contain text,label")
    train = train[["text", "label"]].copy()
    train["label"] = train["label"].astype(int)
    train.insert(0, "row_id", [f"ag_train_{i:06d}" for i in range(len(train))])
    fit_idx, val_idx = train_test_split(
        np.arange(len(train)), test_size=0.20,
        stratify=train["label"], random_state=seed,
    )
    fit = train.iloc[np.sort(fit_idx)].reset_index(drop=True)
    validation = train.iloc[np.sort(val_idx)].reset_index(drop=True)

    raw_test = pd.read_csv(
        test_path, header=None, names=["raw_label", "title", "description"],
    )
    test = pd.DataFrame({
        "row_id": [f"ag_test_{i:05d}" for i in range(len(raw_test))],
        "text": raw_test["title"].fillna("").astype(str) + " "
                + raw_test["description"].fillna("").astype(str),
        "label": raw_test["raw_label"].astype(int) - 1,
    })
    return fit, validation, test


def load_trec(root: Path):
    required = [root / "train_clean.csv", root / "validation_clean.csv", root / "test_clean.csv"]
    if not all(path.is_file() for path in required):
        raise FileNotFoundError("TREC clean train/validation/test files are required")
    return tuple(pd.read_csv(path) for path in required)


def _allocate_removals(y: np.ndarray, budget: int, rng) -> np.ndarray:
    classes, counts = np.unique(y, return_counts=True)
    # Downsample the largest half of classes.  This is class-dependent, avoids
    # erasing an already rare class, and is deterministic for a fixed seed.
    order = classes[np.argsort(counts)[::-1]]
    chosen_classes = order[: max(1, len(order) // 2)]
    pools = {int(cls): list(rng.permutation(np.where(y == cls)[0])) for cls in chosen_classes}
    selected = []
    while len(selected) < budget:
        progressed = False
        for cls in chosen_classes:
            pool = pools[int(cls)]
            # Preserve at least two examples from every class.
            if len(pool) > 2 and len(selected) < budget:
                selected.append(pool.pop())
                progressed = True
        if not progressed:
            raise RuntimeError("class-imbalance budget would erase a class")
    return np.asarray(sorted(selected), dtype=int)


def inject_noise(clean_train: pd.DataFrame, noise_rate: int, seed: int):
    clean_train = clean_train.reset_index(drop=True).copy()
    y = clean_train["label"].to_numpy(dtype=int)
    total_budget = int(round(len(clean_train) * int(noise_rate) / 100.0))
    remove_budget = total_budget // 2
    flip_budget = total_budget - remove_budget
    rng = np.random.default_rng(seed)

    removed = _allocate_removals(y, remove_budget, rng)
    keep_mask = np.ones(len(clean_train), dtype=bool)
    keep_mask[removed] = False
    remaining = np.flatnonzero(keep_mask)
    flipped = np.sort(rng.choice(remaining, size=flip_budget, replace=False))
    classes = np.sort(np.unique(y))
    mapping = {int(cls): int(classes[(i + 1) % len(classes)]) for i, cls in enumerate(classes)}

    noisy = clean_train.iloc[remaining].copy()
    original_to_noisy = {int(original): pos for pos, original in enumerate(remaining)}
    for original in flipped:
        noisy.iloc[original_to_noisy[int(original)], noisy.columns.get_loc("label")] = mapping[int(y[original])]
    noisy = noisy.reset_index(drop=True)

    removal_manifest = pd.DataFrame({
        "row_id": clean_train.iloc[removed]["row_id"].to_numpy(),
        "row_index": removed,
        "clean_label": y[removed],
        "noisy_label": pd.array([pd.NA] * len(removed), dtype="Int64"),
        "noise_type": "class_imbalance",
    })
    flip_manifest = pd.DataFrame({
        "row_id": clean_train.iloc[flipped]["row_id"].to_numpy(),
        "row_index": flipped,
        "clean_label": y[flipped],
        "noisy_label": [mapping[int(value)] for value in y[flipped]],
        "noise_type": "asymmetric_label_noise",
    })
    manifest = pd.concat([removal_manifest, flip_manifest], ignore_index=True)
    return noisy, manifest, mapping


def write_dataset(name, fit, validation, test, output_root: Path, noise_rate: int, seed: int):
    root = output_root / name
    noise_dir = root / f"noise_{noise_rate}"
    noise_dir.mkdir(parents=True, exist_ok=False)
    validation.to_csv(root / "validation_clean.csv", index=False)
    test.to_csv(root / "test_clean.csv", index=False)
    noisy, manifest, mapping = inject_noise(fit, noise_rate, seed)
    noisy.to_csv(noise_dir / "train_noisy.csv", index=False)
    manifest.to_csv(noise_dir / "noise_manifest.csv", index=False)
    report = {
        "dataset": name,
        "requested_noise_percent": int(noise_rate),
        "source_training_rows": int(len(fit)),
        "post_imbalance_training_rows": int(len(noisy)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "noise_counts": manifest["noise_type"].value_counts().to_dict(),
        "asymmetric_mapping": mapping,
        "seed": int(seed),
    }
    report_path = noise_dir / "generation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["train_noisy_sha256"] = sha256(noise_dir / "train_noisy.csv")
    report["manifest_sha256"] = sha256(noise_dir / "noise_manifest.csv")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--ag-train", required=True)
    parser.add_argument("--ag-test", required=True)
    parser.add_argument("--trec-root", required=True)
    parser.add_argument("--noise-rate", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    ag = load_agnews(Path(args.ag_train), Path(args.ag_test), args.seed)
    trec = load_trec(Path(args.trec_root))
    reports = {
        "agnews": write_dataset("agnews", *ag, output_root, args.noise_rate, args.seed),
        "trec": write_dataset("trec", *trec, output_root, args.noise_rate, args.seed),
    }
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
