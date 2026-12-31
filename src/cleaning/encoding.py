"""Stable, missing-value-preserving encodings for CKD categorical fields."""

from __future__ import annotations

from typing import Final

import pandas as pd


CKD_CATEGORY_CODES: Final[dict[str, dict[str, int]]] = {
    "sg": {"1.005": 0, "1.010": 1, "1.015": 2, "1.020": 3, "1.025": 4},
    "al": {str(level): level for level in range(6)},
    "su": {str(level): level for level in range(6)},
    "rbc": {"normal": 0, "abnormal": 1},
    "pc": {"normal": 0, "abnormal": 1},
    "pcc": {"notpresent": 0, "present": 1},
    "ba": {"notpresent": 0, "present": 1},
    "htn": {"no": 0, "yes": 1},
    "dm": {"no": 0, "yes": 1},
    "cad": {"no": 0, "yes": 1},
    "appet": {"good": 0, "poor": 1},
    "pe": {"no": 0, "yes": 1},
    "ane": {"no": 0, "yes": 1},
    "classification": {"notckd": 0, "ckd": 1},
}


def encode_ckd_categories(frame: pd.DataFrame) -> pd.DataFrame:
    """Encode known CKD categories as nullable integers; leave missing values null.

    Unknown non-missing categories raise an error instead of being silently
    conflated with missing data or assigned an unstable code.
    """
    encoded = frame.copy()

    for column, mapping in CKD_CATEGORY_CODES.items():
        if column not in encoded.columns:
            continue

        source = encoded[column].astype("string")
        codes = source.map(mapping)
        unknown = source.notna() & codes.isna()
        if unknown.any():
            values = sorted(source.loc[unknown].unique().tolist())
            raise ValueError(f"Catégories inconnues dans {column!r} : {values}")
        encoded[column] = codes.astype("Int64")

    return encoded
