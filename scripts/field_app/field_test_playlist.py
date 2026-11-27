"""Catalogue of the known test calls played from the Mac speakers.

Four sources, each tagged with the species a phone should report:

- ``fixtures``: the xeno-canto clips in ``tests/fixtures/field_audio/``,
  labelled by ``manifest.toml`` (hand-verified ground truth);
- ``bluefin``: snippets in the ``bluefin_bird_snippets_v1`` cache bundle,
  labelled by its ``snippets.csv``. Those labels are the server's BirdNET
  v2.4 calls (confidence 0.8-0.99), not human ground truth, so the log
  records ``label_source`` and the label confidence;
- ``house_finch``: ``tests/house_finch.wav``;
- ``call_spacing``: sequences of one isolated call at fixed onset intervals,
  built by ``build_call_spacing_fixtures.py`` into the fixture cache. Each
  carries the expected call count and onset offsets, which the playback log
  records for ``score_session.py``'s per-call scoring. Not in the default
  source set; ask for it with ``--sources call_spacing``.

Ambience clips have no expected species; detections during them are
reported separately rather than counted as hits or misses.
"""

from __future__ import annotations

import csv
import json
import os
import random
import tomllib
import wave
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from birdnet_v3_label_lookup import REPO_ROOT, BirdnetV3LabelTable

FIXTURE_DIRECTORY = REPO_ROOT / "tests" / "fixtures" / "field_audio"
FIXTURE_MANIFEST_PATH = FIXTURE_DIRECTORY / "manifest.toml"
HOUSE_FINCH_PATH = REPO_ROOT / "tests" / "house_finch.wav"
HOUSE_FINCH_COMMON_NAME = "House Finch"
HOUSE_FINCH_SCIENTIFIC_NAME = "Haemorhous mexicanus"
# Mirrors scripts/fetch_field_fixtures.py (CACHE_ENV / DEFAULT_CACHE).
FIELD_FIXTURE_CACHE_ENVIRONMENT_VARIABLE = "MINIMAPPR_FIELD_FIXTURE_CACHE"
DEFAULT_FIELD_FIXTURE_CACHE = Path.home() / ".cache" / "minimappr" / "field_fixtures"
BLUEFIN_BUNDLE_NAME = "bluefin_bird_snippets_v1"
BLUEFIN_LABELS_FILENAME = "snippets.csv"
CALL_SPACING_BUNDLE_NAME = "call_spacing_v1"
CALL_SPACING_TRUTH_FILENAME = "truth.json"

SOURCE_FIXTURES = "fixtures"
SOURCE_BLUEFIN = "bluefin"
SOURCE_HOUSE_FINCH = "house_finch"
SOURCE_CALL_SPACING = "call_spacing"
# Default --sources: the species-identification sets. call_spacing is opt-in.
ALL_SOURCES = (SOURCE_FIXTURES, SOURCE_BLUEFIN, SOURCE_HOUSE_FINCH)
KNOWN_SOURCES = ALL_SOURCES + (SOURCE_CALL_SPACING,)
ROLE_BIRD = "bird"
ROLE_AMBIENCE = "ambience"
LABEL_SOURCE_MANIFEST = "fixture_manifest"
LABEL_SOURCE_BLUEFIN_SERVER = "bluefin_server_birdnet_v24"
LABEL_SOURCE_FILENAME = "filename"
LABEL_SOURCE_CALL_SPACING = "call_spacing_truth"


@dataclass(frozen=True)
class PlayableCall:
    """One playable clip and the species it should produce."""

    path: Path
    source: str
    role: str
    duration_s: float
    expected_common_name: str | None
    expected_scientific_name: str | None
    expected_label_id: int | None
    label_source: str
    label_confidence: float | None = None
    # Call-level truth (call_spacing source only): onsets are seconds from the
    # start of the WAV; call_species lists each call's species in order.
    expected_call_count: int | None = None
    expected_call_onsets_s: tuple[float, ...] | None = None
    expected_call_species: tuple[str, ...] | None = None
    expected_call_label_ids: tuple[int | None, ...] | None = None

    @property
    def name(self) -> str:
        return self.path.name

    def to_log_fields(self) -> dict:
        fields = asdict(self)
        fields["path"] = str(self.path)
        fields["file"] = self.path.name
        return fields


def wav_duration_s(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / float(handle.getframerate())


def _with_v3_label(call: PlayableCall, label_table: BirdnetV3LabelTable | None) -> PlayableCall:
    """Attach the V3 row id and canonical names when the species is in the table."""
    if label_table is None or call.role != ROLE_BIRD:
        return call
    if call.expected_call_species is not None:
        call = replace(call, expected_call_label_ids=tuple(
            getattr(label_table.find(name), "label_id", None) for name in call.expected_call_species
        ))
    label = label_table.find(call.expected_common_name, call.expected_scientific_name)
    if label is None:
        return call
    return replace(
        call,
        expected_label_id=label.label_id,
        expected_common_name=label.common_name_en,
        expected_scientific_name=label.scientific_name,
    )


def fixture_calls(manifest_path: Path = FIXTURE_MANIFEST_PATH) -> list[PlayableCall]:
    manifest = tomllib.loads(manifest_path.read_text())
    calls = []
    for clip in manifest["clip"]:
        path = manifest_path.parent / clip["file"]
        is_bird = clip.get("role", ROLE_BIRD) == ROLE_BIRD
        calls.append(
            PlayableCall(
                path=path,
                source=SOURCE_FIXTURES,
                role=ROLE_BIRD if is_bird else ROLE_AMBIENCE,
                duration_s=wav_duration_s(path),
                expected_common_name=clip["species"] if is_bird else None,
                expected_scientific_name=(clip.get("scientific_name") or None) if is_bird else None,
                expected_label_id=None,
                label_source=LABEL_SOURCE_MANIFEST,
            )
        )
    return calls


def default_bluefin_directory() -> Path:
    cache = Path(os.environ.get(FIELD_FIXTURE_CACHE_ENVIRONMENT_VARIABLE, DEFAULT_FIELD_FIXTURE_CACHE))
    return cache / BLUEFIN_BUNDLE_NAME


def bluefin_calls(bundle_directory: Path) -> list[PlayableCall]:
    """Snippets listed in the bundle's snippets.csv (the extracted bundle nests
    one directory deep, so the CSV is searched for rather than assumed)."""
    labels_files = sorted(bundle_directory.rglob(BLUEFIN_LABELS_FILENAME)) if bundle_directory.is_dir() else []
    if not labels_files:
        return []
    labels_path = labels_files[0]
    calls = []
    with labels_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            path = labels_path.parent / row["file"]
            if not path.is_file():
                continue
            is_bird = row.get("role") == ROLE_BIRD
            confidence = row.get("label_confidence")
            calls.append(
                PlayableCall(
                    path=path,
                    source=SOURCE_BLUEFIN,
                    role=ROLE_BIRD if is_bird else ROLE_AMBIENCE,
                    duration_s=wav_duration_s(path),
                    expected_common_name=row["label"] if is_bird else None,
                    expected_scientific_name=None,
                    expected_label_id=None,
                    label_source=LABEL_SOURCE_BLUEFIN_SERVER,
                    label_confidence=float(confidence) if confidence else None,
                )
            )
    return calls


def house_finch_calls(path: Path = HOUSE_FINCH_PATH) -> list[PlayableCall]:
    if not path.is_file():
        return []
    return [
        PlayableCall(
            path=path,
            source=SOURCE_HOUSE_FINCH,
            role=ROLE_BIRD,
            duration_s=wav_duration_s(path),
            expected_common_name=HOUSE_FINCH_COMMON_NAME,
            expected_scientific_name=HOUSE_FINCH_SCIENTIFIC_NAME,
            expected_label_id=None,
            label_source=LABEL_SOURCE_FILENAME,
        )
    ]


def default_call_spacing_directory() -> Path:
    cache = Path(os.environ.get(FIELD_FIXTURE_CACHE_ENVIRONMENT_VARIABLE, DEFAULT_FIELD_FIXTURE_CACHE))
    return cache / CALL_SPACING_BUNDLE_NAME


def call_spacing_calls(bundle_directory: Path) -> list[PlayableCall]:
    """Clips listed in the bundle's truth.json; empty when it has not been built."""
    truth_path = bundle_directory / CALL_SPACING_TRUTH_FILENAME
    if not truth_path.is_file():
        return []
    truth = json.loads(truth_path.read_text())
    calls = []
    for clip in truth["clips"]:
        path = bundle_directory / clip["file"]
        if not path.is_file():
            continue
        calls.append(
            PlayableCall(
                path=path,
                source=SOURCE_CALL_SPACING,
                role=ROLE_BIRD,
                duration_s=wav_duration_s(path),
                expected_common_name=clip["expected_common_name"],
                expected_scientific_name=clip.get("expected_scientific_name"),
                expected_label_id=None,
                label_source=LABEL_SOURCE_CALL_SPACING,
                expected_call_count=int(clip["call_count"]),
                expected_call_onsets_s=tuple(float(onset) for onset in clip["onset_offsets_s"]),
                expected_call_species=tuple(clip["call_species"]),
            )
        )
    return calls


@dataclass(frozen=True)
class PlaylistSelection:
    sources: tuple[str, ...] = ALL_SOURCES
    name_filters: tuple[str, ...] = ()
    include_ambience: bool = True
    maximum_clip_count: int | None = None
    repeat_count: int = 1
    shuffle_seed: int | None = None


def build_playlist(
    selection: PlaylistSelection,
    label_table: BirdnetV3LabelTable | None,
    bluefin_directory: Path | None = None,
    call_spacing_directory: Path | None = None,
) -> list[PlayableCall]:
    """Catalogue → filtered, optionally shuffled, repeated play order."""
    catalogue: list[PlayableCall] = []
    if SOURCE_FIXTURES in selection.sources:
        catalogue += fixture_calls()
    if SOURCE_HOUSE_FINCH in selection.sources:
        catalogue += house_finch_calls()
    if SOURCE_BLUEFIN in selection.sources:
        catalogue += bluefin_calls(bluefin_directory or default_bluefin_directory())
    if SOURCE_CALL_SPACING in selection.sources:
        catalogue += call_spacing_calls(call_spacing_directory or default_call_spacing_directory())
    catalogue = [_with_v3_label(call, label_table) for call in catalogue]
    if not selection.include_ambience:
        catalogue = [call for call in catalogue if call.role == ROLE_BIRD]
    if selection.name_filters:
        lowered = [needle.lower() for needle in selection.name_filters]
        catalogue = [
            call for call in catalogue
            if any(needle in call.name.lower() or needle in (call.expected_common_name or "").lower() for needle in lowered)
        ]
    if selection.maximum_clip_count is not None:
        catalogue = catalogue[: selection.maximum_clip_count]
    playlist = []
    for repeat_index in range(selection.repeat_count):
        round_order = list(catalogue)
        if selection.shuffle_seed is not None:
            random.Random(selection.shuffle_seed + repeat_index).shuffle(round_order)
        playlist += round_order
    return playlist
