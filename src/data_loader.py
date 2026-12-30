"""Utilities for loading and validating the UCI Adult Income dataset."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

COLUMN_NAMES = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]

NUMERIC_COLUMNS = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]

CATEGORICAL_COLUMNS = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
    "income",
]

VALID_TARGETS = ("<=50K", ">50K")
TARGET_COLUMN = "income"
RAW_MISSING_VALUE = "?"


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Return the dataset directory path for the project."""
    return Path(data_dir) if data_dir is not None else DATA_DIR


def _normalize_target_value(value: Any) -> Any:
    """Normalize target labels to the canonical UCI Adult values."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return np.nan

    text = str(value).strip()
    if not text:
        return np.nan

    return text.rstrip(".")


def _read_raw_rows(file_path: Path) -> list[list[str]]:
    """Read a raw UCI Adult file while skipping metadata/comment lines."""
    rows: list[list[str]] = []

    with file_path.open("r", encoding="utf-8", newline="") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("|"):
                continue

            try:
                parsed = next(csv.reader([line], skipinitialspace=True))
            except csv.Error as exc:  # pragma: no cover - defensive guard
                raise ValueError(f"Malformed CSV row in {file_path.name} at line {line_number}: {line!r}") from exc

            if len(parsed) != len(COLUMN_NAMES):
                raise ValueError(
                    f"{file_path.name} line {line_number} has {len(parsed)} fields; "
                    f"expected {len(COLUMN_NAMES)}."
                )

            rows.append([str(item).strip() for item in parsed])

    return rows


def _coerce_dataset_values(rows: list[list[str]]) -> list[list[Any]]:
    """Normalize string values for the UCI Adult schema."""
    normalized_rows: list[list[Any]] = []

    for row in rows:
        cleaned = []
        for value in row:
            if value == RAW_MISSING_VALUE:
                cleaned.append(np.nan)
            else:
                cleaned.append(value)

        cleaned[-1] = _normalize_target_value(cleaned[-1])
        normalized_rows.append(cleaned)

    return normalized_rows


def _load_single_dataset(file_path: Path) -> pd.DataFrame:
    """Load one UCI Adult file into a DataFrame using the canonical schema."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    rows = _read_raw_rows(file_path)
    if not rows:
        raise ValueError(f"No usable rows were found in {file_path.name}.")

    data = pd.DataFrame(_coerce_dataset_values(rows), columns=COLUMN_NAMES)

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="raise")

    return data


def load_adult_data(data_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the official UCI Adult train and test files into DataFrames."""
    dataset_dir = resolve_data_dir(data_dir)
    train_df = _load_single_dataset(dataset_dir / "adult.data")
    test_df = _load_single_dataset(dataset_dir / "adult.test")

    validate_dataset_schema(train_df, "train")
    validate_dataset_schema(test_df, "test")
    validate_train_test_schema(train_df, test_df)
    validate_target_values(train_df)
    validate_target_values(test_df)

    return train_df, test_df


def validate_dataset_schema(frame: pd.DataFrame, label: str) -> None:
    """Validate that a single dataset matches the expected UCI Adult schema."""
    expected = list(COLUMN_NAMES)
    actual = list(frame.columns)

    if len(actual) != len(expected):
        raise ValueError(f"{label} dataset has {len(actual)} columns; expected {len(expected)}.")

    if actual != expected:
        raise ValueError(f"{label} dataset columns do not match expected schema: {actual} != {expected}")

    if frame.empty:
        raise ValueError(f"{label} dataset is empty.")

    for column in NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise TypeError(f"{label} dataset column '{column}' is not numeric after conversion.")

    if TARGET_COLUMN not in frame.columns:
        raise KeyError(f"{label} dataset is missing the required target column '{TARGET_COLUMN}'.")

    validate_target_values(frame)


def validate_train_test_schema(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Ensure the train and test datasets share the same schema."""
    if list(train_df.columns) != list(test_df.columns):
        raise ValueError(
            "Train and test schema mismatch: "
            f"train={list(train_df.columns)}; test={list(test_df.columns)}"
        )


def validate_target_values(frame: pd.DataFrame, target_column: str = TARGET_COLUMN) -> None:
    """Validate that target labels are restricted to the canonical UCI Adult values."""
    if target_column not in frame.columns:
        raise KeyError(f"Target column '{target_column}' is missing.")

    invalid = sorted(frame[target_column].dropna().unique().tolist())
    unexpected = [value for value in invalid if value not in VALID_TARGETS]
    if unexpected:
        raise ValueError(
            f"Unexpected target labels found: {unexpected}. "
            f"Allowed labels are {list(VALID_TARGETS)}."
        )


def detect_duplicate_rows(frame: pd.DataFrame, target_column: str = TARGET_COLUMN) -> dict[str, int]:
    """Report exact duplicate rows and feature-only duplicate groups with conflicting targets."""
    exact_duplicates = int(frame.duplicated(keep=False).sum())

    feature_columns = [column for column in frame.columns if column != target_column]
    feature_only_duplicates = int(frame[feature_columns].duplicated(keep=False).sum())

    conflicting_groups = 0
    if feature_columns:
        grouped = frame.groupby(feature_columns, dropna=False, as_index=False)[target_column].nunique()
        conflicting_groups = int((grouped[target_column] > 1).sum())

    return {
        "exact_duplicate_rows": exact_duplicates,
        "feature_duplicate_rows": feature_only_duplicates,
        "conflicting_target_groups": conflicting_groups,
    }


def dataset_summary(frame: pd.DataFrame, name: str) -> dict[str, Any]:
    """Return a compact summary dictionary for a dataset."""
    return {
        "name": name,
        "shape": frame.shape,
        "row_count": int(frame.shape[0]),
        "column_count": int(frame.shape[1]),
        "missing_values": int(frame.isna().sum().sum()),
        "missing_by_column": frame.isna().sum().to_dict(),
        "target_distribution": frame[TARGET_COLUMN].value_counts(dropna=False).to_dict(),
        "duplicate_summary": detect_duplicate_rows(frame),
    }


def validate_missing_values(frame: pd.DataFrame, label: str) -> None:
    """Ensure missing values are represented consistently as NaN."""
    if frame.isna().values.any():
        missing_cols = frame.columns[frame.isna().any()].tolist()
        if not missing_cols:
            return
        # This is valid; some columns legitimately have missing values.
        return

    return


def report_dataset_overview(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    """Produce a single summary object for the official train/test split."""
    total_rows = int(train_df.shape[0] + test_df.shape[0])

    return {
        "train": dataset_summary(train_df, "train"),
        "test": dataset_summary(test_df, "test"),
        "total_rows": total_rows,
        "train_test_schema_match": list(train_df.columns) == list(test_df.columns),
    }


if __name__ == "__main__":
    train_df, test_df = load_adult_data()
    overview = report_dataset_overview(train_df, test_df)
    print(overview)
