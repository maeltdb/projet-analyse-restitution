"""Generate CKD missingness charts and summary tables from the train CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.analysis.missingness import create_missingness_report
from src.cleaning.ckd import apply_ckd_plausibility, normalize_ckd_values


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Produit la cartographie et les taux de valeurs manquantes CKD."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "kidney_disease_train.csv",
        help="CSV train nettoyé (par défaut : data/kidney_disease_train.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "derived" / "missingness",
        help="Dossier de sortie (par défaut : data/derived/missingness).",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Fichier d'entrée introuvable : {args.input}")

    raw = pd.read_csv(args.input)
    normalized, parse_counts = normalize_ckd_values(raw)
    cleaned, plausibility_counts = apply_ckd_plausibility(normalized)
    outputs = create_missingness_report(cleaned, args.output_dir)

    print(f"Erreurs de conversion en manquants : {sum(parse_counts.values())}")
    print(f"Valeurs implausibles converties en manquants : {sum(plausibility_counts.values())}")
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
