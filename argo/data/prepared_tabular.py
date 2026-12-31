"""Load frozen tabular splits without importing experiment runners."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from .dataset import TabularDataset
from .paper_registry import (
    PaperBundle, _encode_animal_frames, _encode_frames, _encode_labels,
    _encode_movie_frames, _encode_titanic_frames,
)

DATA = Path(os.environ.get("ARGO_REAL_SPLITS", "/home/extra_home/weijun/official_datasets_20261029/prepared_seeds_61_65/real_splits"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def split_paths(name: str, seed: int):
    root = DATA / name / f"seed_{seed}"
    return root, root / "split.json", root / "train.csv", root / "validation.csv", root / "test.csv"


def encoded_frames(name: str, clean: pd.DataFrame, val: pd.DataFrame,
                   test: pd.DataFrame, label: str):
    train_raw = clean.rename(columns={"class": label})
    val_raw = val.rename(columns={"class": label})
    test_raw = test.rename(columns={"class": label})
    if name == "movie":
        Xtr, Xv, Xte, _ = _encode_movie_frames(train_raw, val_raw, test_raw)
    elif name == "animal":
        Xtr, Xv, Xte, _, _ = _encode_animal_frames(train_raw, val_raw, test_raw)
    elif name == "titanic":
        Xtr, Xv, Xte, _ = _encode_titanic_frames(train_raw, val_raw, test_raw)
    else:
        Xtr, Xv, Xte, _ = _encode_frames(train_raw, val_raw, test_raw, label)
    return Xtr, Xv, Xte


def make_prepared_bundle(name: str, seed: int):
    root, manifest_path, train_path, val_path, test_path = split_paths(name, seed)
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    label = meta["label"]
    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)
    test = pd.read_csv(test_path)
    Xtr, Xv, Xte = encoded_frames(name, train.rename(columns={label: "class"}),
                                  val.rename(columns={label: "class"}),
                                  test.rename(columns={label: "class"}), label)
    ytr, yv, yte, class_names = _encode_labels(train[label], val[label], test[label])
    audit = {
        "dataset": name,
        "protocol": meta.get("policy", "frozen real-world split"),
        "noise_source": "real-world",
        "train_path": str(train_path), "validation_path": str(val_path), "test_path": str(test_path),
        "split_manifest": str(manifest_path),
        "train_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
        "test_labels_used_during_cleaning": False,
        "noise_rate": None,
        "input_sha256": {key: sha256(path) for key, path in {
            "train": train_path, "validation": val_path, "test": test_path,
        }.items()},
    }
    dataset = TabularDataset(
        X_train=Xtr, y_train=ytr, X_val=Xv, y_val=yv, X_test=Xte, y_test=yte,
        feature_names=None, class_names=class_names, name=name, modality="tabular",
        metadata={"paper_audit": audit, "split_manifest": meta},
        raw_train_df=train.copy(), raw_val_df=val.copy(), label_col=label,
    )
    return PaperBundle(dataset=dataset, audit=audit)
