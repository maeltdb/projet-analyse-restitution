"""Missing-data summaries and figures for the CKD dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter


MISSINGNESS_FILE_NAMES: Final = {
    "matrix": "missingness_matrix.png",
    "comissing_heatmap": "comissing_heatmap.png",
    "rates_by_variable": "missing_rates_by_variable.png",
    "rates_by_class": "missing_rates_by_class.png",
    "variable_summary": "missing_rates_by_variable.csv",
    "class_summary": "missing_rates_by_class.csv",
}


def summarize_missingness(
    frame: pd.DataFrame,
    *,
    target: str = "classification",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return missing counts/rates per variable and per observed target class."""
    if target not in frame.columns:
        raise ValueError(f"La colonne cible {target!r} est absente.")

    variable_summary = pd.DataFrame(
        {
            "variable": frame.columns,
            "missing_count": frame.isna().sum().to_numpy(),
            "total_count": len(frame),
        }
    )
    variable_summary["missing_rate"] = (
        variable_summary["missing_count"] / variable_summary["total_count"]
        if len(frame)
        else 0.0
    )

    feature_columns = [column for column in frame.columns if column != target]
    class_rows: list[dict[str, object]] = []
    labels = frame[target].dropna().drop_duplicates().tolist()
    for label in labels:
        class_rows.extend(
            {
                "classification": label,
                "variable": column,
                "missing_count": int(frame.loc[frame[target].eq(label), column].isna().sum()),
                "total_count": int(frame[target].eq(label).sum()),
            }
            for column in feature_columns
        )

    class_summary = pd.DataFrame(
        class_rows,
        columns=("classification", "variable", "missing_count", "total_count"),
    )
    if not class_summary.empty:
        class_summary["missing_rate"] = (
            class_summary["missing_count"] / class_summary["total_count"]
        )
    else:
        class_summary["missing_rate"] = pd.Series(dtype="float64")

    return variable_summary, class_summary


def create_missingness_report(
    frame: pd.DataFrame,
    output_dir: Path,
    *,
    target: str = "classification",
) -> dict[str, Path]:
    """Write the missingness matrix, co-missing heatmap, rates, and CSV summaries."""
    if frame.empty:
        raise ValueError("Impossible de produire une cartographie sans observations.")
    if target not in frame.columns:
        raise ValueError(f"La colonne cible {target!r} est absente.")

    output_dir.mkdir(parents=True, exist_ok=True)
    variable_summary, class_summary = summarize_missingness(frame, target=target)
    paths = {
        name: output_dir / file_name
        for name, file_name in MISSINGNESS_FILE_NAMES.items()
    }

    fig, axis = plt.subplots(
        figsize=(max(10, len(frame.columns) * 0.55), max(5, min(14, len(frame) * 0.035)))
    )
    axis.imshow(
        frame.isna().to_numpy(dtype=int),
        aspect="auto",
        interpolation="nearest",
        cmap="Greys",
    )
    axis.set_xticks(range(len(frame.columns)), labels=frame.columns, rotation=90)
    axis.set_xlabel("Variables")
    axis.set_ylabel("Patients (ordre du fichier)")
    axis.set_title("Cartographie des valeurs manquantes")
    fig.tight_layout()
    fig.savefig(paths["matrix"], dpi=160)
    plt.close(fig)

    missing_indicators = frame.isna().astype(float)
    correlation = missing_indicators.corr().fillna(0.0)
    variable_missing = missing_indicators.any(axis=0).to_numpy()
    for position, has_missing in enumerate(variable_missing):
        correlation.iloc[position, position] = 1.0 if has_missing else 0.0

    fig, axis = plt.subplots(
        figsize=(max(8, len(frame.columns) * 0.5), max(6, len(frame.columns) * 0.45))
    )
    image = axis.imshow(correlation, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    axis.set_xticks(range(len(frame.columns)), labels=frame.columns, rotation=90)
    axis.set_yticks(range(len(frame.columns)), labels=frame.columns)
    axis.set_title("Corrélation des indicateurs de données manquantes")
    fig.colorbar(image, ax=axis, label="Corrélation de Pearson")
    fig.tight_layout()
    fig.savefig(paths["comissing_heatmap"], dpi=160)
    plt.close(fig)

    rates = variable_summary.sort_values("missing_rate")
    fig, axis = plt.subplots(figsize=(10, max(5, len(rates) * 0.3)))
    axis.barh(rates["variable"], rates["missing_rate"], color="#4472C4")
    axis.set_xlim(0, 1)
    axis.set_xlabel("Taux manquant")
    axis.set_title("Taux de valeurs manquantes par variable")
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    fig.tight_layout()
    fig.savefig(paths["rates_by_variable"], dpi=160)
    plt.close(fig)

    feature_columns = [column for column in frame.columns if column != target]
    fig, axis = plt.subplots(figsize=(12, max(5, len(frame.columns) * 0.3)))
    if class_summary.empty:
        axis.text(0.5, 0.5, "Aucune classe observée", ha="center", va="center")
        axis.set_axis_off()
    else:
        pivot = class_summary.pivot(
            index="variable", columns="classification", values="missing_rate"
        ).reindex(feature_columns)
        labels = pivot.columns.tolist()
        positions = range(len(pivot.index))
        width = 0.8 / len(labels)
        for offset, label in enumerate(labels):
            axis.barh(
                [position - 0.4 + width * (offset + 0.5) for position in positions],
                pivot[label].fillna(0),
                height=width,
                label=str(label),
            )
        axis.set_yticks(list(positions), labels=pivot.index)
        axis.set_xlim(0, 1)
        axis.set_xlabel("Taux manquant")
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.legend(title=target)
    axis.set_title("Taux de valeurs manquantes par variable et par classe")
    fig.tight_layout()
    fig.savefig(paths["rates_by_class"], dpi=160)
    plt.close(fig)

    variable_summary.to_csv(paths["variable_summary"], index=False)
    class_summary.to_csv(paths["class_summary"], index=False)
    return paths
