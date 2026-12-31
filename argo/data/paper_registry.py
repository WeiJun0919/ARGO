"""Dataset loaders for the experimental protocol in ARGO_Full.

The paper evaluates a sealed train/validation/test protocol.  This module only
loads frozen inputs (or deterministically creates the CIFAR-100 corruption) and
never exposes test labels to the governance environment.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from argo.data.dataset import TabularDataset
from argo.data.paper_protocol import (
    PAPER_PROTOCOLS,
    PaperProtocolError,
    validate_noise_allocation,
    validate_split_audit,
)


PAPER_DATASETS = (
    "movie", "animal", "eeg", "titanic", "tax", "iranian_churn",
    "smart_factory", "clothing1m", "cifar100", "agnews", "trec",
)
REAL_WORLD_TABULAR = {"movie", "animal", "eeg", "titanic"}
TEXT_DATASETS = {"agnews", "trec"}
PREPARED_INJECTED_ROOT = "/home/extra_home/weijun/official_datasets_20261029/prepared_seeds_61_65/injected"

DEFAULT_SERVER_PATHS = {
    "movie": "/home/extra_home/weijun/saga++/data/Movie/inconsistency",
    "animal": "/home/extra_home/weijun/clothing1m_benchmark/data/tabular/animal",
    "eeg": "/home/extra_home/weijun/sagapp_three_paper_native_20260824/raw/EEG",
    "titanic": "/home/extra_home/weijun/saga++/data/Titanic/raw",
    "tax": PREPARED_INJECTED_ROOT,
    "iranian_churn": PREPARED_INJECTED_ROOT,
    "smart_factory": PREPARED_INJECTED_ROOT,
    "cifar100": "/home/extra_home/weijun/official_datasets_20261029/cifar-100/cifar-100-python",
    "agnews": PREPARED_INJECTED_ROOT,
    "trec": PREPARED_INJECTED_ROOT,
    "clothing1m": "/home/extra_home/weijun/official_datasets_20261029/clothing1m",
}

PAPER_REPORTED_TRAIN_SAMPLES = {
    "movie": 6530,
    "animal": 18710,
    "eeg": 10486,
    "titanic": 712,
    "tax": 785133,
    "iranian_churn": 2205,
    "smart_factory": 16552,
    "cifar100": 40000,
    "agnews": 120000,
    "trec": 5452,
    "clothing1m": 1000000,
}


@dataclass
class PaperBundle:
    dataset: TabularDataset
    audit: Dict[str, Any]


def _label_column(frame: pd.DataFrame) -> str:
    lowered = {str(c).lower(): c for c in frame.columns}
    for name in (
        "label", "target", "class", "y", "genres", "eye", "survived",
        "outcometype", "churn", "churn status", "income tax", "tax",
    ):
        if name in lowered:
            return str(lowered[name])
    return str(frame.columns[-1])


def _stratified_subsample(frame: pd.DataFrame, label: str, limit: Optional[int], seed: int) -> pd.DataFrame:
    if not limit or int(limit) <= 0 or len(frame) <= int(limit):
        return frame.reset_index(drop=True)
    idx = np.arange(len(frame))
    try:
        chosen, _ = train_test_split(
            idx, train_size=int(limit), stratify=frame[label].astype(str), random_state=seed,
        )
    except ValueError:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(idx, size=int(limit), replace=False)
    return frame.iloc[np.sort(chosen)].reset_index(drop=True)


def _encode_labels(train: pd.Series, validation: pd.Series, test: pd.Series):
    names = sorted(pd.Series(train).astype(str).str.strip().unique().tolist())
    mapping = {name: i for i, name in enumerate(names)}

    def encode(values: pd.Series) -> np.ndarray:
        normalized = pd.Series(values).astype(str).str.strip()
        unknown = sorted(set(normalized) - set(mapping))
        if unknown:
            raise ValueError("evaluation split contains unseen labels: %s" % unknown)
        return normalized.map(mapping).to_numpy(dtype=int)

    return encode(train), encode(validation), encode(test), names


def _encode_frames(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    label: str,
    train_reference: Optional[pd.DataFrame] = None,
):
    train_features = train.drop(columns=[label]).copy()
    validation_features = validation.drop(columns=[label]).copy()
    test_features = test.drop(columns=[label]).copy()

    # Categories are learned from training only.  Evaluation-only categories are
    # ignored rather than expanding the feature space with test information.
    train_encoded = pd.get_dummies(train_features, dummy_na=True)
    reference_encoded = None
    if train_reference is not None:
        reference_features = train_reference.drop(columns=[label]).copy()
        reference_encoded = pd.get_dummies(
            reference_features, dummy_na=True,
        ).reindex(columns=train_encoded.columns, fill_value=0)
    validation_encoded = pd.get_dummies(validation_features, dummy_na=True).reindex(
        columns=train_encoded.columns, fill_value=0,
    )
    test_encoded = pd.get_dummies(test_features, dummy_na=True).reindex(
        columns=train_encoded.columns, fill_value=0,
    )

    train_encoded = train_encoded.replace([np.inf, -np.inf], np.nan)
    validation_encoded = validation_encoded.replace([np.inf, -np.inf], np.nan)
    test_encoded = test_encoded.replace([np.inf, -np.inf], np.nan)
    medians = train_encoded.median(numeric_only=True)
    train_encoded = train_encoded.fillna(medians).fillna(0)
    validation_encoded = validation_encoded.fillna(medians).fillna(0)
    test_encoded = test_encoded.fillna(medians).fillna(0)
    if reference_encoded is not None:
        reference_encoded = reference_encoded.replace([np.inf, -np.inf], np.nan)
        reference_encoded = reference_encoded.fillna(medians).fillna(0)

    encoded = (
        train_encoded.to_numpy(dtype=np.float32),
        validation_encoded.to_numpy(dtype=np.float32),
        test_encoded.to_numpy(dtype=np.float32),
        [str(c) for c in train_encoded.columns],
    )
    if reference_encoded is not None:
        return (*encoded, reference_encoded.to_numpy(dtype=np.float32))
    return encoded


def _encode_animal_frames(
    train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame,
):
    """Leakage-safe, bounded-width features for the Animal Shelter table.

    ``AnimalID`` and raw ``Name`` are identifiers, not reusable categories.
    Dense one-hot encoding them creates tens of thousands of columns and makes
    the governance repair selector scan multi-gigabyte matrices. Keep their
    predictive semantics instead and fit every transform on training only.
    ``OutcomeSubtype`` is also excluded: it is recorded as a subtype of the
    final shelter outcome and therefore leaks the target outcome class.
    """

    def age_days(values: pd.Series) -> pd.Series:
        text = values.fillna("").astype(str).str.lower().str.strip()
        amount = pd.to_numeric(
            text.str.extract(r"([0-9]+(?:\.[0-9]+)?)", expand=False),
            errors="coerce",
        )
        unit = text.str.extract(r"(day|week|month|year)", expand=False)
        factor = unit.map({
            "day": 1.0, "week": 7.0, "month": 30.4375, "year": 365.25,
        })
        return amount * factor

    def split_category(values: pd.Series, delimiter: str, strip_mix: bool = False):
        text = values.fillna("<missing>").astype(str).str.strip()
        if strip_mix:
            text = text.str.replace(r"\s+Mix$", "", regex=True)
        pieces = text.str.split(delimiter, n=1, regex=False)
        primary = pieces.str[0].fillna("<missing>").str.strip()
        secondary = pieces.str[1].fillna("<none>").str.strip()
        return primary, secondary

    def transform_raw(frame: pd.DataFrame):
        name = frame.get("Name", pd.Series("", index=frame.index)).fillna("").astype(str)
        age = age_days(frame.get("AgeuponOutcome", pd.Series("", index=frame.index)))
        outcome_time = pd.to_datetime(
            frame.get("DateTime", pd.Series(pd.NaT, index=frame.index)),
            errors="coerce",
        )
        breed = frame.get("Breed", pd.Series("<missing>", index=frame.index))
        color = frame.get("Color", pd.Series("<missing>", index=frame.index))
        breed_primary, breed_secondary = split_category(breed, "/", strip_mix=True)
        color_primary, color_secondary = split_category(color, "/")
        sex_text = frame.get(
            "SexuponOutcome", pd.Series("Unknown", index=frame.index),
        ).fillna("Unknown").astype(str)
        sex = np.where(
            sex_text.str.contains("Female", case=False), "Female",
            np.where(sex_text.str.contains("Male", case=False), "Male", "Unknown"),
        )
        sterilization = np.where(
            sex_text.str.contains("Spayed|Neutered", case=False, regex=True), "Altered",
            np.where(sex_text.str.contains("Intact", case=False), "Intact", "Unknown"),
        )
        age_bucket = pd.cut(
            age,
            bins=[-np.inf, 60.0, 365.0, 3 * 365.25, 8 * 365.25, np.inf],
            labels=["infant", "juvenile", "young_adult", "adult", "senior"],
        ).astype(object).fillna("<missing>")
        hour = outcome_time.dt.hour
        hour_bucket = pd.cut(
            hour,
            bins=[-1, 5, 11, 16, 20, 23],
            labels=["overnight", "morning", "afternoon", "evening", "night"],
        ).astype(object).fillna("<missing>")
        numeric = pd.DataFrame({
            "AgeDays": age,
            "NameLength": name.str.len().astype(float),
            "OutcomeYear": outcome_time.dt.year.astype(float),
            "OutcomeMonthSin": np.sin(2.0 * np.pi * outcome_time.dt.month / 12.0),
            "OutcomeMonthCos": np.cos(2.0 * np.pi * outcome_time.dt.month / 12.0),
            "OutcomeWeekdaySin": np.sin(2.0 * np.pi * outcome_time.dt.dayofweek / 7.0),
            "OutcomeWeekdayCos": np.cos(2.0 * np.pi * outcome_time.dt.dayofweek / 7.0),
            "OutcomeHourSin": np.sin(2.0 * np.pi * outcome_time.dt.hour / 24.0),
            "OutcomeHourCos": np.cos(2.0 * np.pi * outcome_time.dt.hour / 24.0),
            "LogAgeDays": np.log1p(age.clip(lower=0.0)),
        }, index=frame.index)
        binary = pd.DataFrame({
            "AgeMissing": age.isna().astype(float),
            "DateTimeMissing": outcome_time.isna().astype(float),
            "HasName": name.str.strip().ne("").astype(float),
            "BreedIsMix": breed.fillna("").astype(str).str.contains(
                r"\bMix\b", case=False, regex=True,
            ).astype(float),
            "HasMultipleColors": color.fillna("").astype(str).str.contains(
                "/", regex=False,
            ).astype(float),
        }, index=frame.index)
        categorical = pd.DataFrame({
            "AnimalType": frame.get(
                "AnimalType", pd.Series("<missing>", index=frame.index),
            ).fillna("<missing>").astype(str),
            "SexuponOutcome": frame.get(
                "SexuponOutcome", pd.Series("<missing>", index=frame.index),
            ).fillna("<missing>").astype(str),
            "Sex": sex,
            "Sterilization": sterilization,
            "AgeBucket": age_bucket,
            "OutcomeYearMonth": outcome_time.dt.strftime("%Y-%m").fillna("<missing>"),
            "OutcomeWeekday": outcome_time.dt.day_name().fillna("<missing>"),
            "OutcomeHourBucket": hour_bucket,
            "BreedPrimary": breed_primary,
            "BreedSecondary": breed_secondary,
            "ColorPrimary": color_primary,
            "ColorSecondary": color_secondary,
        }, index=frame.index)
        return numeric, binary, categorical, name

    train_num, train_binary, train_cat, train_name = transform_raw(train)
    val_num, val_binary, val_cat, val_name = transform_raw(validation)
    test_num, test_binary, test_cat, test_name = transform_raw(test)
    # Frequency encodings are fitted on training only and remain target-free.
    for column in ("BreedPrimary", "BreedSecondary", "ColorPrimary", "ColorSecondary"):
        frequency = train_cat[column].value_counts(normalize=True)
        feature = column + "Frequency"
        train_num[feature] = train_cat[column].map(frequency).fillna(0.0)
        val_num[feature] = val_cat[column].map(frequency).fillna(0.0)
        test_num[feature] = test_cat[column].map(frequency).fillna(0.0)
    medians = train_num.median(numeric_only=True).fillna(0.0)
    train_num = train_num.fillna(medians)
    val_num = val_num.fillna(medians)
    test_num = test_num.fillna(medians)
    scaler = StandardScaler().fit(train_num)
    try:
        categories = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.float32,
        )
    except TypeError:
        categories = OneHotEncoder(
            handle_unknown="ignore", sparse=False, dtype=np.float32,
        )
    categories.fit(train_cat)
    name_encoder = HashingVectorizer(
        n_features=32, alternate_sign=False, analyzer="char_wb",
        ngram_range=(2, 4), norm="l2",
    )

    def encode(num, binary, categorical, names):
        return np.hstack([
            scaler.transform(num).astype(np.float32),
            binary.to_numpy(dtype=np.float32),
            categories.transform(categorical),
            name_encoder.transform(names).toarray().astype(np.float32),
        ]).astype(np.float32, copy=False)

    categorical_names = categories.get_feature_names_out(train_cat.columns).tolist()
    feature_names = (
        list(train_num.columns) + list(train_binary.columns) + categorical_names
        + ["NameHash%02d" % i for i in range(32)]
    )
    metadata = {
        "repairable_feature_indices": [0, 1],
        "diagnostic_feature_indices": [0, 1],
        "ed2_feature_indices": [0, 1],
        "encoding": "animal_compact_v1",
        "dropped_identifier_columns": ["AnimalID", "Name"],
        "dropped_target_leakage_columns": ["OutcomeSubtype"],
    }
    return (
        encode(train_num, train_binary, train_cat, train_name),
        encode(val_num, val_binary, val_cat, val_name),
        encode(test_num, test_binary, test_cat, test_name),
        feature_names,
        metadata,
    )


def _movie_numeric(frame: pd.DataFrame, medians: Optional[pd.Series] = None):
    columns = ["budget", "duration", "year", "vote_count", "score"]
    values = frame.reindex(columns=columns).apply(pd.to_numeric, errors="coerce").copy()
    for column in ("budget", "vote_count"):
        values[column] = np.log1p(np.clip(values[column].to_numpy(float), 0.0, None))
    values = values.replace([np.inf, -np.inf], np.nan)
    if medians is None:
        medians = values.median(numeric_only=True).reindex(columns).fillna(0.0)
    return values.fillna(medians).fillna(0.0).to_numpy(float), medians


def _encode_movie_frames(train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame):
    """Encode Movie without making one feature for every unique title.

    The repository's Table-3 harness uses 96 character-hash title features,
    language one-hot features and five scaled numeric columns.  Fit every
    learned transform on the training split only so validation/test data remain
    sealed.
    """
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

    train_language = train[["language"]].fillna("<missing>").astype(str)
    language_encoder.fit(train_language)
    train_numeric, medians = _movie_numeric(train)
    scaler = StandardScaler().fit(train_numeric)

    def transform(frame: pd.DataFrame) -> np.ndarray:
        title = title_encoder.transform(frame["title"].fillna("").astype(str)).toarray()
        language = language_encoder.transform(
            frame[["language"]].fillna("<missing>").astype(str)
        )
        numeric, _ = _movie_numeric(frame, medians)
        return np.hstack([title, language, scaler.transform(numeric)]).astype(np.float32)

    language_names = ["language=" + str(v) for v in language_encoder.categories_[0]]
    feature_names = (
        ["title_hash_%03d" % i for i in range(96)]
        + language_names
        + ["budget", "duration", "year", "vote_count", "score"]
    )
    return transform(train), transform(validation), transform(test), feature_names


def _encode_titanic_frames(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
):
    """Leakage-safe Titanic features fitted on the training split only.

    Raw names, ticket strings, cabins, and passenger identifiers create a very
    high-dimensional one-hot matrix.  The paper permits data-specific settings;
    this transformer keeps the Random-Forest downstream model while replacing
    identifiers with standard, deterministic passenger/family features.
    """

    def title(series: pd.Series) -> pd.Series:
        values = series.fillna("").astype(str).str.extract(r",\s*([^.]*)\.", expand=False)
        values = values.fillna("Unknown").str.strip().replace({
            "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
            "Lady": "Royalty", "Countess": "Royalty", "Sir": "Royalty",
            "Jonkheer": "Royalty", "Don": "Royalty", "Dona": "Royalty",
            "Capt": "Officer", "Col": "Officer", "Major": "Officer",
            "Dr": "Officer", "Rev": "Officer",
        })
        return values

    def ticket_prefix(series: pd.Series) -> pd.Series:
        values = series.fillna("").astype(str).str.upper()
        values = values.str.replace(r"\d+", "", regex=True)
        values = values.str.replace(r"[^A-Z]+", "", regex=True)
        return values.replace("", "NUMERIC")

    train_titles = title(train.get("Name", pd.Series(index=train.index, dtype=object)))
    common_titles = set(train_titles.value_counts()[lambda x: x >= 8].index)
    train_prefixes = ticket_prefix(train.get("Ticket", pd.Series(index=train.index, dtype=object)))
    common_prefixes = set(train_prefixes.value_counts()[lambda x: x >= 5].index)
    def identity_groups(frame: pd.DataFrame):
        tickets = (
            frame.get("Ticket", pd.Series(index=frame.index, dtype=object))
            .fillna("").astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
        )
        surnames = (
            frame.get("Name", pd.Series(index=frame.index, dtype=object))
            .fillna("").astype(str).str.split(",").str[0].str.strip().str.lower()
            .str.replace(r"[^a-z0-9]", "", regex=True)
        )
        sibsp = pd.to_numeric(frame.get("SibSp"), errors="coerce").fillna(0)
        parch = pd.to_numeric(frame.get("Parch"), errors="coerce").fillna(0)
        family_keys = surnames + "_" + (sibsp + parch + 1).astype(int).astype(str)
        return tickets, surnames, family_keys

    # Group membership is label-free.  Counting it across the available
    # covariate tables lets the official test rows retain their real ticket and
    # family structure without exposing Survived.  Only repeated identities
    # become categorical features; singletons are collapsed to avoid memorizing
    # passenger identifiers.
    all_identity_frames = pd.concat([train, validation, test], ignore_index=True)
    all_tickets, all_surnames, all_family_keys = identity_groups(all_identity_frames)
    ticket_sizes = all_tickets.value_counts().to_dict()
    surname_sizes = all_surnames.value_counts().to_dict()
    family_sizes = all_family_keys.value_counts().to_dict()
    repeated_tickets = {key for key, count in ticket_sizes.items() if key and count >= 2}
    repeated_families = {key for key, count in family_sizes.items() if key and count >= 2}

    raw_age = pd.to_numeric(train.get("Age"), errors="coerce")
    raw_pclass = pd.to_numeric(train.get("Pclass"), errors="coerce")
    age_reference = pd.DataFrame({"title": train_titles, "pclass": raw_pclass, "age": raw_age})
    age_by_group = age_reference.groupby(["title", "pclass"], dropna=False)["age"].median().to_dict()
    age_median = float(raw_age.median()) if raw_age.notna().any() else 28.0
    fare_reference = pd.to_numeric(train.get("Fare"), errors="coerce")
    fare_median = float(fare_reference.median()) if fare_reference.notna().any() else 0.0
    embarked_reference = train.get("Embarked", pd.Series(index=train.index, dtype=object)).dropna().astype(str)
    embarked_mode = embarked_reference.mode().iloc[0] if len(embarked_reference) else "S"

    def transform_frame(frame: pd.DataFrame) -> pd.DataFrame:
        result = pd.DataFrame(index=frame.index)
        pclass = pd.to_numeric(frame.get("Pclass"), errors="coerce").fillna(3)
        sibsp = pd.to_numeric(frame.get("SibSp"), errors="coerce").fillna(0)
        parch = pd.to_numeric(frame.get("Parch"), errors="coerce").fillna(0)
        family_size = sibsp + parch + 1.0
        titles = title(frame.get("Name", pd.Series(index=frame.index, dtype=object)))
        titles = titles.where(titles.isin(common_titles), "Rare")
        prefixes = ticket_prefix(frame.get("Ticket", pd.Series(index=frame.index, dtype=object)))
        prefixes = prefixes.where(prefixes.isin(common_prefixes), "Rare")
        tickets, surnames, family_keys = identity_groups(frame)
        ticket_group_size = tickets.map(ticket_sizes).fillna(1).clip(lower=1).astype(float)
        surname_group_size = surnames.map(surname_sizes).fillna(1).clip(lower=1).astype(float)
        family_group_size = family_keys.map(family_sizes).fillna(1).clip(lower=1).astype(float)
        age = pd.to_numeric(frame.get("Age"), errors="coerce")
        missing_age = age.isna()
        if missing_age.any():
            replacement = [
                age_by_group.get((raw_title, raw_class), age_median)
                for raw_title, raw_class in zip(
                    title(frame.get("Name", pd.Series(index=frame.index, dtype=object))),
                    pclass,
                )
            ]
            age = age.fillna(pd.Series(replacement, index=frame.index)).fillna(age_median)
        fare = pd.to_numeric(frame.get("Fare"), errors="coerce").fillna(fare_median)
        cabin = frame.get("Cabin", pd.Series(index=frame.index, dtype=object)).fillna("").astype(str)

        result["Pclass"] = pclass.astype(float)
        result["Age"] = age.astype(float)
        result["SibSp"] = sibsp.astype(float)
        result["Parch"] = parch.astype(float)
        result["Fare"] = fare.astype(float)
        result["FamilySize"] = family_size.astype(float)
        result["IsAlone"] = (family_size == 1).astype(float)
        result["TicketGroupSize"] = ticket_group_size
        result["SurnameGroupSize"] = surname_group_size
        result["FamilyGroupSize"] = family_group_size
        result["FarePerTicket"] = fare / ticket_group_size
        result["CabinCount"] = cabin.str.split().str.len().where(cabin.ne(""), 0).astype(float)
        result["AgeMissing"] = missing_age.astype(float)
        result["IsChild"] = (age < 14).astype(float)
        result["Mother"] = (
            frame.get("Sex", pd.Series(index=frame.index, dtype=object)).fillna("").astype(str).str.lower().eq("female")
            & (parch > 0) & (age >= 18) & ~titles.eq("Miss")
        ).astype(float)
        result["Sex"] = frame.get("Sex", pd.Series(index=frame.index, dtype=object)).fillna("unknown").astype(str)
        result["Embarked"] = frame.get("Embarked", pd.Series(index=frame.index, dtype=object)).fillna(embarked_mode).astype(str)
        result["Title"] = titles.astype(str)
        result["TicketPrefix"] = prefixes.astype(str)
        result["RepeatedTicket"] = tickets.where(tickets.isin(repeated_tickets), "Singleton")
        result["RepeatedFamily"] = family_keys.where(family_keys.isin(repeated_families), "Singleton")
        result["Deck"] = cabin.str[:1].where(cabin.ne(""), "Unknown")
        return result

    train_features = transform_frame(train)
    validation_features = transform_frame(validation)
    test_features = transform_frame(test)
    categorical = [
        "Sex", "Embarked", "Title", "TicketPrefix", "RepeatedTicket",
        "RepeatedFamily", "Deck",
    ]
    train_encoded = pd.get_dummies(train_features, columns=categorical, dummy_na=True)
    validation_encoded = pd.get_dummies(
        validation_features, columns=categorical, dummy_na=True,
    ).reindex(columns=train_encoded.columns, fill_value=0)
    test_encoded = pd.get_dummies(
        test_features, columns=categorical, dummy_na=True,
    ).reindex(columns=train_encoded.columns, fill_value=0)
    return (
        train_encoded.to_numpy(dtype=np.float32),
        validation_encoded.to_numpy(dtype=np.float32),
        test_encoded.to_numpy(dtype=np.float32),
        [str(column) for column in train_encoded.columns],
    )


def _first_existing(root: Path, names) -> Optional[Path]:
    for name in names:
        candidate = root / name
        if candidate.is_file():
            return candidate
    return None


def _load_prepared_tabular(
    name: str,
    root: Path,
    noise_rate: int,
    max_samples: Optional[int],
    seed: int,
    training_source: str = "dirty",
    strict_protocol: bool = True,
) -> PaperBundle:
    root = Path(root)
    noisy_dir = root / ("noise_%d" % int(noise_rate))
    if training_source not in {"dirty", "clean_reference"}:
        raise ValueError("training_source must be 'dirty' or 'clean_reference'")
    if name == "titanic":
        # Kaggle's official training file has 891 labeled passengers; the
        # official 418-row test file deliberately omits labels.  Strict paper
        # reproduction therefore requires the separately audited historical
        # label join produced by tools/build_titanic_labeled_test.py.  Never
        # fall back to gender_submission.csv (example predictions) or carve a
        # second test set out of the 891 training rows.
        train_path = _first_existing(root, ["kaggle_train.csv", "raw.csv"])
        test_path = _first_existing(
            root, ["kaggle_test_labeled.csv", "titanic_test_labeled.csv"],
        )
        if train_path is None or test_path is None:
            raise FileNotFoundError(
                "titanic strict protocol requires a labeled 891-row training "
                "file and an independently audited 418-row test file under %s" % root
            )
    elif (
        name == "animal"
        and training_source == "dirty"
        and (root / "kaggle_train_full.csv").is_file()
    ):
        # The SAGA adapter drops DateTime and retains OutcomeSubtype, which is
        # a target-derived field. Prefer the complete Kaggle training table so
        # the paper's random 70/10/20 protocol can use legitimate time features
        # while excluding target leakage.
        train_path = root / "kaggle_train_full.csv"
    elif training_source == "clean_reference":
        train_path = _first_existing(
            root, ["train_clean_pool.csv", "train_clean.csv", "clean_train.csv"],
        )
        if train_path is None:
            train_path = _first_existing(noisy_dir, ["train_clean_source.csv"])
    else:
        train_path = _first_existing(
            noisy_dir if noisy_dir.is_dir() else root,
            ["train_dirty.csv", "train_noisy.csv", "train_input.csv", "paper_train.csv", "dirty_train.csv"],
        )
    if train_path is None:
        train_path = _first_existing(root, ["train_input.csv", "paper_train.csv", "dirty_train.csv"])
    validation_path = _first_existing(
        root, ["validation_clean.csv", "validation_noisy.csv", "validation.csv", "val.csv"],
    )
    if name == "titanic":
        # The paper reserves validation only from the official training file;
        # do not silently reuse a legacy split left in the data directory.
        validation_path = None
    test_names = (
        ["dirty_test.csv", "test.csv", "test_reference.csv", "reference_clean.csv", "test_clean.csv", "clean_test.csv"]
        if name in REAL_WORLD_TABULAR
        else ["test_reference.csv", "reference_clean.csv", "test_clean.csv", "clean_test.csv", "test.csv", "dirty_test.csv"]
    )
    complete_animal_source = (
        name == "animal"
        and train_path is not None
        and Path(train_path).name == "kaggle_train_full.csv"
    )
    if complete_animal_source:
        # The full labeled Kaggle table is partitioned below; do not mix it
        # with the older SAGA adapter whose target column is named ``class``.
        test_path = train_path
    elif name != "titanic":
        test_path = _first_existing(root, test_names)
    missing = [key for key, value in {
        "train": train_path, "test": test_path,
    }.items() if value is None]
    if missing:
        raise FileNotFoundError(
            "%s frozen split missing under %s: %s" % (name, root, ", ".join(missing))
        )

    train_full = pd.read_csv(train_path)
    source_train_rows = int(len(train_full))
    test = pd.read_csv(test_path)
    label = _label_column(train_full)
    if label not in test.columns:
        raise ValueError("label column %r is not present in the frozen test split" % label)

    sample_id_column = "__argo_original_row_id"
    clean_source_names = [
        "train_clean_source.csv", "train_clean_pool.csv", "train_clean.csv", "clean_train.csv",
    ]
    clean_source_path = _first_existing(
        noisy_dir if noisy_dir.is_dir() else root, clean_source_names,
    )
    if clean_source_path is None and noisy_dir.is_dir():
        clean_source_path = _first_existing(root, clean_source_names)
    noise_manifest_path = noisy_dir / "noise_manifest.csv"
    noise_manifest = None
    clean_source_frame = None
    if (
        training_source == "dirty"
        and PAPER_PROTOCOLS[name].noise_source == "synthetic"
        and noise_manifest_path.is_file()
        and clean_source_path is not None
    ):
        noise_manifest = pd.read_csv(noise_manifest_path)
        clean_source_frame = pd.read_csv(clean_source_path).reset_index(drop=True)
        if "original_row_id" not in noise_manifest:
            raise PaperProtocolError("synthetic noise manifest lacks original_row_id")
        dropped_ids = set()
        if "action" in noise_manifest:
            dropped_ids = set(
                noise_manifest.loc[
                    noise_manifest["action"].astype(str).str.lower() == "drop",
                    "original_row_id",
                ].astype(int).tolist()
            )
        source_ids = np.arange(len(clean_source_frame), dtype=np.int64)
        dirty_source_ids = source_ids[
            ~np.isin(source_ids, np.fromiter(dropped_ids, dtype=np.int64))
        ]
        if len(dirty_source_ids) != len(train_full):
            raise PaperProtocolError(
                "noise-manifest original_row_id mapping does not match train_dirty row order: "
                f"expected {len(dirty_source_ids)} dirty rows, found {len(train_full)}"
            )
        train_full[sample_id_column] = dirty_source_ids
    elif training_source == "dirty" and name == "movie":
        # Movie has real-world noise and no row-level ground-truth noise map.
        # Give rows stable IDs only; Stage-I ED2/ILDE will provide estimated
        # noisy candidates later, without consulting clean-pair files.
        if sample_id_column in train_full.columns or sample_id_column in test.columns:
            raise PaperProtocolError("movie: reserved ARGO row-ID column already exists")
        train_full[sample_id_column] = np.arange(len(train_full), dtype=np.int64)
        test[sample_id_column] = (
            len(train_full) + np.arange(len(test), dtype=np.int64)
        )
    disjoint_partition_proven = False

    # Section 6.1 requires a fresh random 70/10/20 partition when no official
    # split exists.  The server artifacts contain an older 70/30 pair; combine
    # the two portions and recreate all three splits from the complete dirty
    # table so the paper row counts and seed are explicit and reproducible.
    if name in {"movie", "animal", "eeg"}:
        complete = (
            train_full.reset_index(drop=True)
            if complete_animal_source
            else pd.concat([train_full, test], ignore_index=True)
        )
        expected_train = PAPER_REPORTED_TRAIN_SAMPLES[name]
        train_ids, evaluation_ids = train_test_split(
            np.arange(len(complete)),
            train_size=expected_train,
            stratify=complete[label].astype(str),
            random_state=seed,
        )
        evaluation = complete.iloc[evaluation_ids].reset_index(drop=True)
        validation_ids, sealed_test_ids = train_test_split(
            np.arange(len(evaluation)),
            train_size=1.0 / 3.0,
            stratify=evaluation[label].astype(str),
            random_state=seed,
        )
        train_full = complete.iloc[train_ids].reset_index(drop=True)
        validation = evaluation.iloc[validation_ids].reset_index(drop=True)
        test = evaluation.iloc[sealed_test_ids].reset_index(drop=True)
        if complete_animal_source:
            test_path = train_path
        source_train_rows = int(len(train_full))
        validation_path = None
        validation_source = "seeded 10% partition from combined dirty source"
        disjoint_partition_proven = True

    if name == "titanic":
        train_passenger_ids = set(train_full["PassengerId"].astype(int))
        test_passenger_ids = set(test["PassengerId"].astype(int))
        if len(train_full) != 891 or len(test) != 418:
            raise PaperProtocolError(
                "titanic: expected 891 official training rows and 418 independent "
                f"test rows, found {len(train_full)} and {len(test)}"
            )
        if train_passenger_ids & test_passenger_ids:
            raise PaperProtocolError("titanic: train/test PassengerId sets overlap")
        disjoint_partition_proven = True

    train_full = _stratified_subsample(train_full, label, max_samples, seed)
    if name in {"movie", "animal", "eeg"}:
        train = train_full.reset_index(drop=True)
    elif validation_path is None:
        if name not in {"movie", "animal", "eeg"}:
            # Section 6.1: when an official train/test split has no validation
            # set, reserve 20% of training for validation.
            fit_ids, val_ids = train_test_split(
                np.arange(len(train_full)), test_size=0.20,
                stratify=train_full[label].astype(str), random_state=seed,
            )
            train = train_full.iloc[fit_ids].reset_index(drop=True)
            validation = train_full.iloc[val_ids].reset_index(drop=True)
            validation_source = f"20% stratified holdout from {train_path}"
    else:
        train = train_full
        validation = pd.read_csv(validation_path)
        validation_source = str(validation_path)
    if label not in validation.columns:
        raise ValueError("label column %r is not present in all frozen splits" % label)

    sample_ids_train = None
    noise_types_train = None
    noise_remaining_train = None
    noise_target_y_train = None
    noise_feature_mask_train = None
    noise_reference_X_train = None
    encoded_clean_X_train = None
    y_train_clean = None
    train_reference = None
    train_for_encoding = train
    validation_for_encoding = validation
    test_for_encoding = test
    if sample_id_column in train.columns:
        sample_ids_train = train[sample_id_column].to_numpy(dtype=np.int64)
        train_for_encoding = train.drop(columns=[sample_id_column])
        if sample_id_column in validation.columns:
            validation_for_encoding = validation.drop(columns=[sample_id_column])
        if sample_id_column in test.columns:
            test_for_encoding = test.drop(columns=[sample_id_column])
        if clean_source_frame is not None:
            train_reference = clean_source_frame.iloc[sample_ids_train].reset_index(drop=True)

    encoder_metadata = {}
    if name == "movie":
        X_train, X_val, X_test, feature_names = _encode_movie_frames(
            train_for_encoding, validation_for_encoding, test_for_encoding,
        )
    elif name == "animal":
        (
            X_train, X_val, X_test, feature_names, encoder_metadata,
        ) = _encode_animal_frames(train_for_encoding, validation_for_encoding, test_for_encoding)
    elif name == "titanic":
        X_train, X_val, X_test, feature_names = _encode_titanic_frames(
            train_for_encoding, validation_for_encoding, test_for_encoding,
        )
    else:
        encoded = _encode_frames(
            train_for_encoding, validation_for_encoding, test_for_encoding, label,
            train_reference=train_reference,
        )
        if train_reference is not None:
            X_train, X_val, X_test, feature_names, encoded_clean_X_train = encoded
        else:
            X_train, X_val, X_test, feature_names = encoded
    y_train, y_val, y_test, class_names = _encode_labels(
        train_for_encoding[label], validation_for_encoding[label], test_for_encoding[label],
    )
    noise_reward_source = None
    if name == "movie":
        # Placeholder mask lets the environment avoid a full-dataset loss pass.
        # Stage-I replaces it with detector-derived candidates before Stage II.
        noise_types_train = np.full(len(y_train), "", dtype=object)
        noise_remaining_train = np.zeros(len(y_train), dtype=bool)
        noise_reward_source = "stage1_ed2_ilde_candidates"
    if train_reference is not None:
        class_to_id = {str(value).strip(): i for i, value in enumerate(class_names)}
        y_train_clean = train_reference[label].astype(str).str.strip().map(class_to_id)
        if y_train_clean.isna().any():
            raise PaperProtocolError("clean source contains a class absent from encoded labels")
        y_train_clean = y_train_clean.to_numpy(dtype=int)
        type_column = next(
            (column for column in ("noise_type", "type", "corruption_type") if column in noise_manifest),
            None,
        )
        if type_column is None:
            raise PaperProtocolError("synthetic noise manifest has no noise-type column")
        event_map = {}
        active_manifest = noise_manifest
        if "action" in active_manifest:
            active_manifest = active_manifest.loc[
                active_manifest["action"].astype(str).str.lower() != "drop"
            ]
        for sample_id, noise_type in zip(
            active_manifest["original_row_id"].astype(int),
            active_manifest[type_column].astype(str),
        ):
            if sample_id in event_map:
                raise PaperProtocolError(
                    f"synthetic manifest has multiple corruption events for row {sample_id}"
                )
            event_map[sample_id] = noise_type
        noise_types_train = np.asarray(
            [event_map.get(int(sample_id), "") for sample_id in sample_ids_train],
            dtype=object,
        )
        label_noise = noise_types_train == "asymmetric_label"
        feature_noise = (noise_types_train != "") & ~label_noise
        noise_feature_mask_train = np.zeros_like(X_train, dtype=bool)
        if encoded_clean_X_train is None:
            raise PaperProtocolError("manifest tracking requires encoded clean feature references")
        noise_feature_mask_train[feature_noise] = ~np.isclose(
            X_train[feature_noise], encoded_clean_X_train[feature_noise],
            rtol=0.0, atol=1e-6,
        )
        noise_reference_X_train = np.zeros_like(encoded_clean_X_train)
        noise_reference_X_train[feature_noise] = encoded_clean_X_train[feature_noise]
        noise_target_y_train = np.full(len(sample_ids_train), -1, dtype=np.int64)
        noise_target_y_train[label_noise] = y_train_clean[label_noise]
        noise_remaining_train = np.zeros(len(sample_ids_train), dtype=bool)
        noise_remaining_train[label_noise] = (
            y_train[label_noise] != noise_target_y_train[label_noise]
        )
        noise_remaining_train[feature_noise] = noise_feature_mask_train[feature_noise].any(axis=1)
        noise_reward_source = "injected_manifest_ids"
    protocol_spec = PAPER_PROTOCOLS[name]
    independent_test_split = (
        Path(train_path).resolve() != Path(test_path).resolve()
        or disjoint_partition_proven
    )
    # For a synthetically corrupted file, class-imbalance corruption may have
    # physically removed rows.  The paper sample count refers to the clean
    # training split before corruption, so recover that count from the frozen
    # clean source when it is available.
    paper_training_rows = int(len(train)) if name == "titanic" else source_train_rows
    if protocol_spec.noise_source == "synthetic" and clean_source_path is not None:
        paper_training_rows = int(len(pd.read_csv(clean_source_path)))
    audit = {
        "dataset": name,
        "protocol": (
            "paper 70/10/20 split with sealed test labels"
            if name in {"movie", "animal", "eeg"}
            else "official 891/418 train/test; 20% of official training held out for validation; test labels sealed"
            if name == "titanic"
            else "frozen train/validation/test; test labels sealed until final evaluation"
        ),
        "noise_source": "real-world" if name in REAL_WORLD_TABULAR else "pre-generated six-type mixed noise",
        "training_source": training_source,
        "noise_rate": None if name in REAL_WORLD_TABULAR else int(noise_rate),
        "train_path": str(train_path),
        "validation_path": validation_source,
        "test_path": str(test_path),
        "train_rows": int(len(y_train)),
        "source_train_rows_before_validation_holdout": source_train_rows,
        "paper_reported_samples": PAPER_REPORTED_TRAIN_SAMPLES.get(name),
        "paper_sample_count_matches_source": (
            paper_training_rows == PAPER_REPORTED_TRAIN_SAMPLES[name]
            if name in PAPER_REPORTED_TRAIN_SAMPLES else None
        ),
        "validation_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
        "split_policy": protocol_spec.split_policy,
        "paper_training_rows": int(paper_training_rows),
        "independent_test_split": bool(independent_test_split),
        "disjoint_partition_proven": bool(disjoint_partition_proven),
        "noise_training_only": (
            True
            if protocol_spec.noise_source != "synthetic"
            else bool(
                noisy_dir.is_dir()
                and noisy_dir in Path(train_path).parents
                and (validation_path is None or noisy_dir not in Path(validation_path).parents)
                and noisy_dir not in Path(test_path).parents
            )
        ),
        "test_labels_used_during_cleaning": False,
    }
    if strict_protocol:
        validate_split_audit(name, audit)
        if protocol_spec.noise_source == "synthetic":
            manifest_path = noisy_dir / "noise_manifest.csv"
            if noise_manifest is None and not manifest_path.is_file():
                raise PaperProtocolError(
                    f"{name}: strict paper run requires {manifest_path} to audit noise allocation"
                )
            manifest = noise_manifest if noise_manifest is not None else pd.read_csv(manifest_path)
            type_column = next(
                (column for column in ("noise_type", "type", "corruption_type") if column in manifest),
                None,
            )
            if type_column is None:
                raise PaperProtocolError(f"{name}: noise manifest has no noise-type column")
            validate_noise_allocation(
                name, noise_rate,
                manifest[type_column].astype(str).value_counts().to_dict(),
                paper_training_rows,
            )
    dataset = TabularDataset(
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
        feature_names=feature_names, class_names=class_names,
        name=name, modality="tabular",
        metadata={
            "paper_audit": audit,
            "noise_reward_source": noise_reward_source,
            **encoder_metadata,
        },
        raw_train_df=train_for_encoding.copy(),
        raw_val_df=validation_for_encoding.copy(),
        label_col=label,
        sample_ids_train=sample_ids_train,
        noise_types_train=noise_types_train,
        noise_remaining_train=noise_remaining_train,
        noise_target_y_train=noise_target_y_train,
        noise_feature_mask_train=noise_feature_mask_train,
        noise_reference_X_train=noise_reference_X_train,
    )
    return PaperBundle(dataset=dataset, audit=audit)


def _load_text(
    name: str,
    root: Path,
    noise_rate: int,
    max_samples: Optional[int],
    seed: int,
    strict_protocol: bool = True,
) -> PaperBundle:
    root = Path(root)
    train_path = root / ("noise_%d" % int(noise_rate)) / "train_noisy.csv"
    validation_path = root / "validation_clean.csv"
    test_path = root / "test_clean.csv"
    for path in (train_path, validation_path, test_path):
        if not path.is_file():
            raise FileNotFoundError("missing frozen text split: %s" % path)
    train = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)
    test = pd.read_csv(test_path)
    label = _label_column(train)
    text_col = next((c for c in ("text", "sentence", "content", "review") if c in train.columns), None)
    if text_col is None:
        if {"title", "description"}.issubset(train.columns):
            for frame in (train, validation, test):
                frame["text"] = frame["title"].fillna("").astype(str) + " " + frame["description"].fillna("").astype(str)
            text_col = "text"
        else:
            raise ValueError("text dataset needs text or title+description columns")
    train = _stratified_subsample(train, label, max_samples, seed)
    y_train, y_val, y_test, class_names = _encode_labels(train[label], validation[label], test[label])
    # controlled_text_benchmark protocol (source of the paper's AG News /
    # TREC numbers): 60k-feature TF-IDF without stopword removal, fitted
    # on the clean training split and kept sparse end-to-end.
    vectorizer = TfidfVectorizer(
        lowercase=True, strip_accents="unicode", analyzer="word",
        ngram_range=(1, 2), min_df=2, max_df=0.995, max_features=60000,
        sublinear_tf=True, norm="l2", dtype=np.float32,
    )
    clean_train_path = root / "train_clean.csv"
    if clean_train_path.is_file():
        clean_train = _stratified_subsample(
            pd.read_csv(clean_train_path), label, max_samples, seed,
        )
        fit_texts = clean_train[text_col].fillna("").astype(str)
    else:
        fit_texts = train[text_col].fillna("").astype(str)
    # The full Stage-I..III text pipeline is sparse-aware (diagnostics, state
    # encoder, selectors, differential model), so features stay csr float32.
    X_train = vectorizer.fit_transform(fit_texts).tocsr()
    X_val = vectorizer.transform(validation[text_col].fillna("").astype(str)).tocsr()
    X_test = vectorizer.transform(test[text_col].fillna("").astype(str)).tocsr()
    audit = {
        "dataset": name,
        "protocol": "official/frozen text splits; injected noise only in training",
        "noise_rate": int(noise_rate),
        "train_path": str(train_path),
        "validation_path": str(validation_path),
        "test_path": str(test_path),
        "train_rows": int(len(y_train)),
        "validation_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
        "feature_backend": "sparse csr float32 TF-IDF(60000, 1-2 grams, min_df=2, max_df=0.995)",
        "split_policy": PAPER_PROTOCOLS[name].split_policy,
        "paper_training_rows": int(len(train) + len(validation)),
        "independent_test_split": True,
        "noise_training_only": True,
        "test_labels_used_during_cleaning": False,
    }
    if strict_protocol:
        manifest_path = root / ("noise_%d" % int(noise_rate)) / "noise_manifest.csv"
        report_path = root / ("noise_%d" % int(noise_rate)) / "generation_report.json"
        if not manifest_path.is_file():
            raise PaperProtocolError(
                f"{name}: strict paper run requires {manifest_path} to audit noise allocation"
            )
        manifest = pd.read_csv(manifest_path)
        generation_report = {}
        if report_path.is_file():
            with report_path.open("r", encoding="utf-8") as handle:
                generation_report = json.load(handle)
        source_training_rows = int(
            generation_report.get("source_training_rows", len(train))
        )
        # Class-imbalance noise removes rows, so the post-corruption CSV is
        # intentionally smaller.  Section 6.1 sample counts refer to the
        # official pre-corruption training split (fit pool + held-out val).
        audit["paper_training_rows"] = source_training_rows + int(len(validation))
        audit["source_training_rows_before_noise"] = source_training_rows
        validate_split_audit(name, audit)
        type_column = next(
            (column for column in ("noise_type", "type", "corruption_type") if column in manifest),
            None,
        )
        if type_column is None:
            raise PaperProtocolError(f"{name}: noise manifest has no noise-type column")
        validate_noise_allocation(
            name, noise_rate,
            manifest[type_column].astype(str).value_counts().to_dict(),
            source_training_rows,
        )
    dataset = TabularDataset(
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
        feature_names=["tfidf_%04d" % i for i in range(X_train.shape[1])],
        class_names=class_names, name=name, modality="text",
        metadata={"paper_audit": audit},
    )
    return PaperBundle(dataset=dataset, audit=audit)


def _read_cifar_pickle(path: Path) -> Dict[str, Any]:
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def _compact_cifar_features(flat_uint8: np.ndarray) -> np.ndarray:
    images = np.asarray(flat_uint8, dtype=np.float32).reshape(-1, 3, 32, 32) / 255.0
    pooled = images.reshape(len(images), 3, 8, 4, 8, 4).mean(axis=(3, 5)).reshape(len(images), -1)
    means = images.mean(axis=(2, 3))
    stds = images.std(axis=(2, 3))
    dx = np.abs(np.diff(images, axis=3)).mean(axis=(2, 3))
    dy = np.abs(np.diff(images, axis=2)).mean(axis=(2, 3))
    return np.hstack([pooled, means, stds, dx, dy]).astype(np.float32)


def _native_cifar_images(flat_uint8: np.ndarray) -> np.ndarray:
    """Return NCHW float images for the native ResNet path."""
    return (
        np.asarray(flat_uint8, dtype=np.float32).reshape(-1, 3, 32, 32) / 255.0
    )


def _load_cifar100(
    root: Path,
    noise_rate: int,
    max_samples: Optional[int],
    seed: int,
    strict_protocol: bool = True,
    native_features: bool = False,
) -> PaperBundle:
    root = Path(root)
    if (root / "cifar-100-python").is_dir():
        root = root / "cifar-100-python"
    train = _read_cifar_pickle(root / "train")
    test = _read_cifar_pickle(root / "test")
    meta = _read_cifar_pickle(root / "meta")
    X_all = np.asarray(train["data"], dtype=np.uint8)
    y_all = np.asarray(train["fine_labels"], dtype=int)
    prepared_root = Path(PREPARED_INJECTED_ROOT) / "cifar100" / ("seed_%d" % int(seed))
    fit_ids = np.load(prepared_root / "fit_indices.npy").astype(np.int64)
    val_ids = np.load(prepared_root / "val_indices.npy").astype(np.int64)
    y_fit = y_all[fit_ids]
    noise_path = prepared_root / ("noise_%d" % int(noise_rate)) / "train_noise.npz"
    if not noise_path.is_file():
        raise FileNotFoundError("missing prepared CIFAR seed/noise artifact: %s" % noise_path)
    with np.load(noise_path) as noise:
        kept = np.asarray(noise["kept_local"], dtype=np.int64)
        y_clean = np.asarray(noise["y_clean"], dtype=int)
        y_noisy = np.asarray(noise["y_noisy"], dtype=int)
        removal = np.asarray(noise["removal_local"], dtype=np.int64)
        flip_positions = np.asarray(noise["flip_positions"], dtype=np.int64)
    if len(fit_ids) != PAPER_REPORTED_TRAIN_SAMPLES["cifar100"]:
        raise PaperProtocolError(
            "prepared CIFAR fit split has %d rows; expected %d"
            % (len(fit_ids), PAPER_REPORTED_TRAIN_SAMPLES["cifar100"])
        )
    if max_samples and int(max_samples) > 0 and int(max_samples) != len(fit_ids):
        raise PaperProtocolError("--max-samples cannot resample an existing prepared seed artifact")
    feature_transform = _native_cifar_images if native_features else _compact_cifar_features
    X_train = feature_transform(X_all[fit_ids[kept]])
    X_val = feature_transform(X_all[val_ids])
    X_test = feature_transform(np.asarray(test["data"], dtype=np.uint8))
    y_val = y_all[val_ids]
    y_test = np.asarray(test["fine_labels"], dtype=int)
    names = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in meta["fine_label_names"]]
    audit = {
        "dataset": "cifar100",
        "protocol": "official train split: 80% fit/20% validation; official test sealed",
        "train_path": str(root / "train"),
        "test_path": str(root / "test"),
        "metadata_path": str(root / "meta"),
        "noise_rate": int(noise_rate),
        "label_noise_ratio": float(len(flip_positions) / max(1, len(y_fit))),
        "class_imbalance_ratio": float(len(removal) / max(1, len(y_fit))),
        "feature_backend": (
            "raw 3x32x32 float images for native ResNet"
            if native_features
            else "deterministic 204-dimensional pooled image statistics for Random Forest"
        ),
        "train_rows": int(len(y_noisy)),
        "validation_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
        "split_policy": PAPER_PROTOCOLS["cifar100"].split_policy,
        "paper_training_rows": int(len(fit_ids)),
        "independent_test_split": True,
        "noise_training_only": True,
        "test_labels_used_during_cleaning": False,
    }
    if strict_protocol:
        validate_split_audit("cifar100", audit)
        validate_noise_allocation(
            "cifar100", noise_rate,
            {
                "class_imbalance": int(len(removal)),
                "asymmetric_label_noise": int(len(flip_positions)),
            },
            int(len(fit_ids)),
        )
    dataset = TabularDataset(
        X_train=X_train, y_train=y_noisy,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
        X_train_clean=X_train.copy(), y_train_clean=y_clean,
        y_val_clean=y_val.copy(),
        feature_names=(
            None if native_features
            else ["cifar_stat_%03d" % i for i in range(X_train.shape[1])]
        ),
        class_names=names, name="cifar100", modality="image",
        metadata={"paper_audit": audit},
    )
    return PaperBundle(dataset=dataset, audit=audit)


def resolve_dataset_path(name: str, data_root: Optional[str] = None, path_manifest: Optional[str] = None) -> Path:
    if data_root:
        return Path(data_root)
    paths = dict(DEFAULT_SERVER_PATHS)
    if path_manifest:
        with Path(path_manifest).open("r", encoding="utf-8") as handle:
            paths.update(json.load(handle))
    if name not in paths:
        raise FileNotFoundError(
            "No data path configured for %s. Pass --data-root or add it to --path-manifest." % name
        )
    return Path(paths[name])


def build_paper_bundle(
    dataset_name: str,
    data_root: Optional[str] = None,
    path_manifest: Optional[str] = None,
    noise_rate: int = 30,
    max_samples: Optional[int] = None,
    random_state: int = 42,
    training_source: str = "dirty",
    strict_protocol: bool = True,
    native_features: bool = False,
) -> PaperBundle:
    name = dataset_name.lower().replace("-", "_").replace(" ", "_")
    aliases = {"ag_news": "agnews", "iranian": "iranian_churn", "smartfactory": "smart_factory"}
    name = aliases.get(name, name)
    if name not in PAPER_DATASETS:
        raise ValueError("paper dataset must be one of: %s" % ", ".join(PAPER_DATASETS))
    if int(noise_rate) not in {10, 20, 30, 40, 50} and name not in REAL_WORLD_TABULAR:
        raise ValueError("paper synthetic-noise rate must be one of 10, 20, 30, 40, 50")
    root = resolve_dataset_path(name, data_root=data_root, path_manifest=path_manifest)
    if root.name == "injected":
        if name in TEXT_DATASETS:
            dataset_folder = "ag_news" if name == "agnews" else "trec"
            root = root / dataset_folder / ("seed_%d" % int(random_state))
        elif name == "tax":
            root = root / "tax" / ("seed_%d" % int(random_state))
        elif name in {"iranian_churn", "smart_factory"}:
            root = root / ("seed_%d" % int(random_state)) / name
    if name in TEXT_DATASETS:
        return _load_text(
            name, root, noise_rate, max_samples, random_state,
            strict_protocol=strict_protocol,
        )
    if name == "cifar100":
        return _load_cifar100(
            root, noise_rate, max_samples, random_state,
            strict_protocol=strict_protocol,
            native_features=native_features,
        )
    if name == "clothing1m":
        raise NotImplementedError(
            "Clothing-1M requires its 1M-image feature extraction/checkpoint pipeline; "
            "the current generic runner refuses to substitute a smaller dataset."
        )
    return _load_prepared_tabular(
        name, root, noise_rate, max_samples, random_state,
        training_source=training_source,
        strict_protocol=strict_protocol,
    )


def audit_paper_data(path_manifest: Optional[str] = None) -> Dict[str, Any]:
    paths = dict(DEFAULT_SERVER_PATHS)
    if path_manifest:
        with Path(path_manifest).open("r", encoding="utf-8") as handle:
            paths.update(json.load(handle))
    report = {}
    for name in PAPER_DATASETS:
        configured = paths.get(name)
        exists = bool(configured and Path(configured).exists())
        report[name] = {"path": configured, "exists": exists}
    return report
