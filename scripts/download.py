"""Download the CKD train and test CSVs into the ignored data directory."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATASET_OWNER = "colearninglounge"
DATASET_SLUG = "chronic-kidney-disease"
DATASET_VERSION = 1
FILE_NAMES = ("kidney_disease_train.csv", "kidney_disease_test.csv")
REQUIRED_COLUMNS = {
    "kidney_disease_train.csv": {"age", "bp", "sg", "classification"},
    "kidney_disease_test.csv": {"id", "age", "bp", "sg"},
}
DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    f"{DATASET_OWNER}/{DATASET_SLUG}"
)


def _validate_csv(path: Path, file_name: str) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.reader(csv_file)
        try:
            columns = {column.strip().lower() for column in next(reader)}
        except StopIteration as exc:
            raise ValueError(f"Le fichier {file_name} téléchargé est vide.") from exc

    missing_columns = REQUIRED_COLUMNS[file_name] - columns
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Colonnes CKD manquantes dans {file_name} : {missing}")


def _download_file(file_name: str, output_dir: Path) -> Path:
    query = urlencode(
        {"datasetVersionNumber": DATASET_VERSION, "fileName": file_name}
    )
    request = Request(
        f"{DOWNLOAD_URL}?{query}",
        headers={"User-Agent": "projet-analyse-restitution/1.0"},
    )

    with urlopen(request, timeout=60) as response:
        content_type = response.headers.get_content_type()
        if content_type not in {"text/csv", "application/octet-stream"}:
            raise ValueError(
                f"Kaggle n'a pas renvoyé un CSV pour {file_name} "
                f"(type reçu : {content_type})."
            )

        with tempfile.NamedTemporaryFile(
            mode="wb", dir=output_dir, prefix=f".{file_name}.", delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            while chunk := response.read(1024 * 1024):
                temporary_file.write(chunk)

    is_valid = False
    try:
        _validate_csv(temporary_path, file_name)
        is_valid = True
        return temporary_path
    finally:
        if not is_valid:
            temporary_path.unlink(missing_ok=True)


def download_dataset(output_dir: Path) -> dict[str, Path]:
    """Download and validate both CKD files before replacing the local copies."""
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_paths: dict[str, Path] = {}
    try:
        for file_name in FILE_NAMES:
            temporary_paths[file_name] = _download_file(file_name, output_dir)

        destinations = {
            file_name: output_dir / file_name for file_name in FILE_NAMES
        }
        for file_name, temporary_path in temporary_paths.items():
            os.replace(temporary_path, destinations[file_name])
        return destinations
    finally:
        for temporary_path in temporary_paths.values():
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Télécharge les CSV CKD train et test dans le dossier data/."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPOSITORY_ROOT / "data",
        help="Dossier de destination (par défaut : data/ à la racine du dépôt).",
    )
    args = parser.parse_args()

    try:
        destinations = download_dataset(args.output_dir)
    except (
        HTTPError,
        URLError,
        TimeoutError,
        OSError,
        UnicodeError,
        csv.Error,
        ValueError,
    ) as exc:
        parser.exit(1, f"Échec du téléchargement CKD : {exc}\n")

    for destination in destinations.values():
        print(f"Fichier téléchargé : {destination}")


if __name__ == "__main__":
    main()
