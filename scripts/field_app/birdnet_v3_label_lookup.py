"""BirdNET+ V3 label table lookup for the field-app test harness.

The phones report V3 CSV row indices (``ix``) as ``label_id``, the same
table the PWA serves at ``/models/birdnet_v3/BirdNET+_V3.0_Global_12K_Labels.csv``.
The scorer matches on ``label_id`` when both sides have one and falls back
to normalised names otherwise, so the CSV is optional: without it every
expected species simply carries ``label_id = None``.

Name normalisation folds case, hyphens and apostrophes because the Bluefin
snippet labels come from the v2.4 table ("black-crowned night-heron") while
V3 spells it "Black-crowned Night Heron".
"""

from __future__ import annotations

import csv
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIRECTORY.parent.parent
BIRDNET_V3_LABELS_FILENAME = "BirdNET+_V3.0_Global_12K_Labels.csv"
BIRDNET_V3_LABELS_RELATIVE_PATH = Path("data") / "models" / "birdnet_v3" / BIRDNET_V3_LABELS_FILENAME
BIRDNET_V3_LABELS_ENVIRONMENT_VARIABLE = "MINIMAPPR_BIRDNET_V3_LABELS"
NAME_NORMALISATION_PATTERN = re.compile(r"[\s\-_'’]+")


def normalise_species_name(name: str | None) -> str:
    """Case/punctuation-insensitive key: 'Black-crowned Night-Heron' == 'black crowned night heron'."""
    if not name:
        return ""
    return NAME_NORMALISATION_PATTERN.sub(" ", name.strip().lower()).strip()


@dataclass(frozen=True)
class BirdnetV3Label:
    label_id: int
    scientific_name: str
    common_name_en: str
    taxon_group: str


class BirdnetV3LabelTable:
    """Index of the V3 CSV by row id, common name and scientific name."""

    def __init__(self, labels: list[BirdnetV3Label]):
        self.labels_by_id = {label.label_id: label for label in labels}
        self._by_common_name = {normalise_species_name(label.common_name_en): label for label in labels}
        self._by_scientific_name = {normalise_species_name(label.scientific_name): label for label in labels}

    def __len__(self) -> int:
        return len(self.labels_by_id)

    def find(self, common_name: str | None = None, scientific_name: str | None = None) -> BirdnetV3Label | None:
        """Scientific name first (unambiguous), then the English common name."""
        scientific_key = normalise_species_name(scientific_name)
        if scientific_key and scientific_key in self._by_scientific_name:
            return self._by_scientific_name[scientific_key]
        common_key = normalise_species_name(common_name)
        if common_key and common_key in self._by_common_name:
            return self._by_common_name[common_key]
        return None

    def by_id(self, label_id: int | None) -> BirdnetV3Label | None:
        return None if label_id is None else self.labels_by_id.get(label_id)


def load_birdnet_v3_label_table(labels_csv_path: Path) -> BirdnetV3LabelTable:
    labels = []
    with labels_csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            labels.append(
                BirdnetV3Label(
                    label_id=int(row["ix"]),
                    scientific_name=row["scientific_name"],
                    common_name_en=row.get("common_name_en") or row.get("common_name") or "",
                    taxon_group=row.get("taxon_group", ""),
                )
            )
    return BirdnetV3LabelTable(labels)


def main_checkout_root() -> Path | None:
    """The primary checkout behind a git worktree: model files are gitignored
    and usually only fetched once, into the main checkout."""
    try:
        common_directory = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return Path(common_directory).parent if common_directory else None


def candidate_label_csv_paths() -> list[Path]:
    candidates = []
    if os.environ.get(BIRDNET_V3_LABELS_ENVIRONMENT_VARIABLE):
        candidates.append(Path(os.environ[BIRDNET_V3_LABELS_ENVIRONMENT_VARIABLE]).expanduser())
    candidates.append(REPO_ROOT / BIRDNET_V3_LABELS_RELATIVE_PATH)
    main_root = main_checkout_root()
    if main_root is not None and main_root != REPO_ROOT:
        candidates.append(main_root / BIRDNET_V3_LABELS_RELATIVE_PATH)
    return candidates


def resolve_label_csv_path(explicit_path: Path | None) -> Path | None:
    """An explicit path must exist; otherwise the first existing candidate, or None."""
    if explicit_path is not None:
        if not explicit_path.is_file():
            raise FileNotFoundError(f"BirdNET V3 labels CSV not found: {explicit_path}")
        return explicit_path
    return next((path for path in candidate_label_csv_paths() if path.is_file()), None)
