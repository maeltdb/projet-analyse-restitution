"""IQR-based outlier review for the CKD numeric measurements."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Final, Literal

import pandas as pd

from src.cleaning.ckd import NUMERIC_COLUMNS


OutlierAction = Literal["keep", "nan"]
REPORT_COLUMNS: Final = (
    "row_position",
    "row_index",
    "column",
    "value",
    "lower_bound",
    "upper_bound",
    "decision",
    "justification",
)


def review_iqr_outliers(
    frame: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    factor: float = 1.5,
    actions: Mapping[str, OutlierAction] | None = None,
    reasons: Mapping[str, str] | None = None,
    reference: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply explicit keep/NaN decisions to IQR outliers and return an audit.

    The default decision is ``keep``: an IQR flag is a review signal, not proof
    of a medically impossible value. Replacing a column's outliers with NaN
    requires a documented ``reasons`` entry for that column. ``reference``
    supplies the data used to calculate the quartiles; pass the training split
    when reviewing validation/test rows to avoid leakage.
    """
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("Le facteur IQR doit être un nombre positif et fini.")

    selected_columns = (
        tuple(column for column in NUMERIC_COLUMNS if column in frame.columns)
        if columns is None
        else tuple(columns)
    )
    missing_columns = set(selected_columns) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Colonnes absentes : {sorted(missing_columns)}")
    reference_frame = frame if reference is None else reference
    missing_reference_columns = set(selected_columns) - set(reference_frame.columns)
    if missing_reference_columns:
        raise ValueError(
            f"Colonnes absentes de la référence : {sorted(missing_reference_columns)}"
        )

    decisions = dict(actions or {})
    documented_reasons = dict(reasons or {})
    unknown_actions = set(decisions) - set(selected_columns)
    if unknown_actions:
        raise ValueError(f"Colonnes d'action non sélectionnées : {sorted(unknown_actions)}")
    unknown_reasons = set(documented_reasons) - set(selected_columns)
    if unknown_reasons:
        raise ValueError(
            f"Colonnes de justification non sélectionnées : {sorted(unknown_reasons)}"
        )
    invalid_actions = {
        column: action
        for column, action in decisions.items()
        if action not in {"keep", "nan"}
    }
    if invalid_actions:
        raise ValueError(f"Actions IQR invalides : {invalid_actions}")
    missing_reasons = {
        column
        for column, action in decisions.items()
        if action == "nan" and not documented_reasons.get(column, "").strip()
    }
    if missing_reasons:
        raise ValueError(
            "Une justification non vide est requise pour remplacer par NaN : "
            f"{sorted(missing_reasons)}"
        )

    cleaned = frame.copy()
    report_rows: list[dict[str, object]] = []

    for column in selected_columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        unparsed = frame[column].notna() & values.isna()
        if unparsed.any():
            raise ValueError(f"La colonne {column!r} contient des valeurs non numériques.")

        reference_values = pd.to_numeric(reference_frame[column], errors="coerce")
        unparsed_reference = reference_frame[column].notna() & reference_values.isna()
        if unparsed_reference.any():
            raise ValueError(
                f"La colonne de référence {column!r} contient des valeurs non numériques."
            )

        observed = reference_values.dropna()
        if observed.empty:
            continue

        q1 = float(observed.quantile(0.25))
        q3 = float(observed.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - factor * iqr
        upper_bound = q3 + factor * iqr
        mask = values.notna() & ((values < lower_bound) | (values > upper_bound))
        positions = [
            position
            for position, is_outlier in enumerate(mask.to_numpy())
            if is_outlier
        ]
        action: OutlierAction = decisions.get(column, "keep")

        if action == "nan" and positions:
            cleaned[column] = values.mask(mask)

        for position in positions:
            value = values.iloc[position]
            direction = "inférieure" if value < lower_bound else "supérieure"
            decision = "kept" if action == "keep" else "set_to_nan"
            report_rows.append(
                {
                    "row_position": position,
                    "row_index": frame.index[position],
                    "column": column,
                    "value": value,
                    "lower_bound": lower_bound,
                    "upper_bound": upper_bound,
                    "decision": decision,
                    "justification": (
                        f"Valeur {direction} aux bornes IQR "
                        f"[{lower_bound:g}, {upper_bound:g}]; "
                        + (
                            "conservée, car une valeur extrême n'est pas à elle seule "
                            "une preuve d'erreur."
                            if action == "keep"
                            else (
                                "remplacée par NaN : "
                                f"{documented_reasons[column].strip()}"
                            )
                        )
                    ),
                }
            )

    report = pd.DataFrame(report_rows, columns=REPORT_COLUMNS)
    return cleaned, report
