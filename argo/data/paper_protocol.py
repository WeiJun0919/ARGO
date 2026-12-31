"""Machine-checkable protocol constraints from ARGO_Full Section 6.1.

This module intentionally contains no target-accuracy calibration.  A run is
paper-compatible only when its data provenance and split sizes satisfy these
constraints before ARGO or the downstream classifier is trained.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping


SIX_TABULAR_NOISE_TYPES = (
    "missing_values_mcar",
    "categorical_value_swap",
    "numerical_outlier",
    "class_imbalance",
    "fd_violation",
    "asymmetric_label_noise",
)

LABEL_AND_IMBALANCE_NOISE_TYPES = (
    "class_imbalance",
    "asymmetric_label_noise",
)

# Existing seed-specific AG News/TREC artifacts contain asymmetric cyclic
# label flips only; all rows are retained and their manifests record that type.
TEXT_LABEL_NOISE_TYPES = (
    "asymmetric_label_noise",
)


@dataclass(frozen=True)
class PaperDatasetProtocol:
    name: str
    modality: str
    paper_training_samples: int
    split_policy: str
    noise_source: str
    noise_types: tuple[str, ...]


PAPER_PROTOCOLS: Mapping[str, PaperDatasetProtocol] = {
    "movie": PaperDatasetProtocol(
        "movie", "tabular", 6530, "random_70_10_20", "real-world", (),
    ),
    "animal": PaperDatasetProtocol(
        "animal", "tabular", 18710, "random_70_10_20", "real-world", (),
    ),
    "eeg": PaperDatasetProtocol(
        "eeg", "tabular", 10486, "random_70_10_20", "real-world", (),
    ),
    # Table 2 reports 712 training rows.  The commonly available labeled
    # Titanic table has 891 rows, so 712 is consistent with reserving 20% for
    # validation.  A strict run still needs an independent labeled test set;
    # re-splitting those same 891 rows a second time is not accepted.
    "titanic": PaperDatasetProtocol(
        "titanic", "tabular", 712, "official_train_test_holdout_20", "real-world", (),
    ),
    "tax": PaperDatasetProtocol(
        "tax", "tabular", 785133, "random_70_10_20", "synthetic", SIX_TABULAR_NOISE_TYPES,
    ),
    "iranian_churn": PaperDatasetProtocol(
        "iranian_churn", "tabular", 2205, "random_70_10_20", "synthetic", SIX_TABULAR_NOISE_TYPES,
    ),
    "smart_factory": PaperDatasetProtocol(
        "smart_factory", "tabular", 16552, "random_70_10_20", "synthetic", SIX_TABULAR_NOISE_TYPES,
    ),
    "clothing1m": PaperDatasetProtocol(
        "clothing1m", "image", 1000000, "official_train_test_holdout_20", "real-world", (),
    ),
    "cifar100": PaperDatasetProtocol(
        "cifar100", "image", 40000, "official_train_test_holdout_20", "synthetic",
        LABEL_AND_IMBALANCE_NOISE_TYPES,
    ),
    "agnews": PaperDatasetProtocol(
        "agnews", "text", 120000, "official_train_test_holdout_20", "synthetic",
        TEXT_LABEL_NOISE_TYPES,
    ),
    "trec": PaperDatasetProtocol(
        "trec", "text", 5452, "official_train_test_holdout_20", "synthetic",
        TEXT_LABEL_NOISE_TYPES,
    ),
}


class PaperProtocolError(RuntimeError):
    """Raised before training when the frozen inputs cannot support the paper protocol."""


def normalize_noise_types(values: Iterable[str]) -> set[str]:
    aliases = {
        "missing": "missing_values_mcar",
        "mcar": "missing_values_mcar",
        "categorical_anomaly": "categorical_value_swap",
        "categorical_swap": "categorical_value_swap",
        "numeric_outlier": "numerical_outlier",
        "functional_dependency": "fd_violation",
        "label_noise": "asymmetric_label_noise",
        "asymmetric_label": "asymmetric_label_noise",
        "asymmetric_cyclic_label_noise": "asymmetric_label_noise",
    }
    return {aliases.get(str(value).strip().lower(), str(value).strip().lower()) for value in values}


def validate_noise_allocation(
    dataset_name: str,
    noise_rate: int,
    counts: Mapping[str, int],
    source_training_rows: int,
) -> None:
    """Validate training-only noise types, total budget, and even allocation."""
    protocol = PAPER_PROTOCOLS[dataset_name]
    if protocol.noise_source != "synthetic":
        return
    normalized = {
        next(iter(normalize_noise_types([key]))): int(value)
        for key, value in counts.items()
    }
    expected_types = set(protocol.noise_types)
    if set(normalized) != expected_types:
        raise PaperProtocolError(
            f"{dataset_name}: noise types {sorted(normalized)} do not match paper "
            f"types {sorted(expected_types)}"
        )
    total = sum(normalized.values())
    expected_total = int(round(int(source_training_rows) * int(noise_rate) / 100.0))
    if total != expected_total:
        raise PaperProtocolError(
            f"{dataset_name}: injected {total} corruptions; paper budget requires {expected_total}"
        )
    values = list(normalized.values())
    if max(values) - min(values) > 1:
        raise PaperProtocolError(
            f"{dataset_name}: corruption budget is not evenly distributed: {normalized}"
        )


def validate_split_audit(dataset_name: str, audit: Mapping[str, object]) -> None:
    """Fail closed when a loader cannot prove the Section 6.1 split."""
    protocol = PAPER_PROTOCOLS[dataset_name]
    errors: list[str] = []
    if audit.get("split_policy") != protocol.split_policy:
        errors.append(
            f"split_policy={audit.get('split_policy')!r}, expected {protocol.split_policy!r}"
        )
    if int(audit.get("paper_training_rows", -1)) != protocol.paper_training_samples:
        errors.append(
            f"paper_training_rows={audit.get('paper_training_rows')!r}, "
            f"expected {protocol.paper_training_samples}"
        )
    if not bool(audit.get("independent_test_split")):
        errors.append("independent labeled test split is not proven")
    if bool(audit.get("test_labels_used_during_cleaning", True)):
        errors.append("test labels are exposed to cleaning/model selection")
    if protocol.noise_source == "synthetic" and not bool(audit.get("noise_training_only")):
        errors.append("synthetic corruption is not proven to be training-only")
    if errors:
        raise PaperProtocolError(f"{dataset_name}: " + "; ".join(errors))
