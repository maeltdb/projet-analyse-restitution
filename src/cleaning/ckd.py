"""Normalization and conservative plausibility checks for the CKD dataset."""

from __future__ import annotations

import math
import re
from typing import Final

import pandas as pd


NUMERIC_COLUMNS: Final = (
    "age",
    "bp",
    "bgr",
    "bu",
    "sc",
    "sod",
    "pot",
    "hemo",
    "pcv",
    "wc",
    "rc",
)
CATEGORICAL_LEVELS: Final = {
    "sg": frozenset({"1.005", "1.010", "1.015", "1.020", "1.025"}),
    "al": frozenset(str(level) for level in range(6)),
    "su": frozenset(str(level) for level in range(6)),
}
MISSING_TOKENS: Final = {"", "?", "na", "n/a", "nan", "none", "null"}
NUMERIC_BOUNDS: Final = {
    "age": (0.0, 120.0),
    # UCI does not specify whether bp is systolic or diastolic; keep this broad.
    "bp": (30.0, 250.0),
}
POSITIVE_COLUMNS: Final = (
    "bp",
    "bgr",
    "bu",
    "sc",
    "sod",
    "pot",
    "hemo",
    "pcv",
    "wc",
    "rc",
)


def _normalize_value(value: object) -> object:
    if not isinstance(value, str):
        return value

    normalized = re.sub(r"\s+", " ", value).strip().casefold()
    return pd.NA if normalized in MISSING_TOKENS else normalized


def _normalize_categorical_level(column: str, value: object) -> object:
    if pd.isna(value):
        return pd.NA

    normalized = _normalize_value(value)
    if not isinstance(normalized, str):
        normalized = str(normalized).casefold()

    try:
        numeric_value = float(normalized)
    except ValueError:
        return normalized

    if not math.isfinite(numeric_value):
        return normalized
    if column == "sg":
        return f"{numeric_value:.3f}"
    if numeric_value.is_integer():
        return str(int(numeric_value))
    return normalized


def normalize_ckd_values(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean whitespace/category spelling and coerce CKD measurements to numbers.

    The returned counts record non-missing values in numeric columns that could
    not be parsed and were therefore converted to missing values.
    """
    cleaned = frame.copy()
    cleaned.columns = [str(column).strip().casefold() for column in cleaned.columns]
    if cleaned.columns.has_duplicates:
        duplicates = cleaned.columns[cleaned.columns.duplicated()].unique().tolist()
        raise ValueError(f"Colonnes dupliquées après normalisation : {duplicates}")

    for column in cleaned.select_dtypes(include=["object", "string", "category"]):
        cleaned[column] = cleaned[column].astype(object).map(_normalize_value)

    for column in CATEGORICAL_LEVELS:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].map(
                lambda value: _normalize_categorical_level(column, value)
            ).astype("string")

    coerced_counts: dict[str, int] = {}
    for column in NUMERIC_COLUMNS:
        if column not in cleaned.columns:
            continue
        original = cleaned[column]
        numeric = pd.to_numeric(original, errors="coerce")
        coerced_counts[column] = int((original.notna() & numeric.isna()).sum())
        cleaned[column] = numeric

    return cleaned, coerced_counts


def apply_ckd_plausibility(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace implausible CKD values with NaN and count them.

    Bounds are deliberately broad because the source does not identify ``bp`` as
    systolic or diastolic blood pressure.
    """
    cleaned = frame.copy()
    counts: dict[str, int] = {}

    for column in NUMERIC_COLUMNS:
        if column not in cleaned.columns:
            continue

        values = pd.to_numeric(cleaned[column], errors="coerce")
        invalid = pd.Series(False, index=cleaned.index)
        invalid |= values.isin([float("-inf"), float("inf")])

        if column in NUMERIC_BOUNDS:
            lower, upper = NUMERIC_BOUNDS[column]
            invalid |= values.notna() & ((values < lower) | (values > upper))

        if column in POSITIVE_COLUMNS:
            invalid |= values.notna() & (values <= 0)

        counts[column] = int(invalid.sum())
        cleaned[column] = values.mask(invalid)

    for column, allowed_levels in CATEGORICAL_LEVELS.items():
        if column not in cleaned.columns:
            continue
        values = cleaned[column].astype("string")
        invalid = values.notna() & ~values.isin(allowed_levels)
        counts[column] = int(invalid.sum())
        cleaned[column] = values.mask(invalid)

    return cleaned, counts
