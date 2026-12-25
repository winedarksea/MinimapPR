#!/usr/bin/env python3
"""Choose the round-1 clips: 50 strongest from different bouts, plus 20 random ones.

The random clips are an equal-probability systematic sample over time of every coyote-labelled
clip, drawn without looking at any score, so the share of "yes" among them estimates how many of the
server's coyote detections are real. A clip that is both random and highly ranked stays random.

    python -m scripts.coyote_review.select_round1
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from scripts.coyote_review.common import (
    COYOTE_LABEL,
    DEFAULT_DATA_DIRECTORY,
    NANOSECONDS_PER_SECOND,
    load_detection_rows,
    night_of,
    used_excluded_node,
    write_json_atomically,
)
from scripts.coyote_review.evidence import ClipEvidence, fused_order, load_clip_evidence

SELECTION_SEED = 20261225
TOP_CLIP_COUNT = 50
RANDOM_CLIP_COUNT = 20
# Clips closer than this are one bout: hearing both teaches little.
BOUT_GAP_SECONDS = 10 * 60.0
MAX_TOP_CLIPS_PER_NIGHT = 8


def systematic_sample(population: list[tuple[int, str]], count: int, seed: int) -> list[str]:
    """Every member of the time-ordered population has the same chance, and picks spread over time."""
    ordered = sorted(population)
    step = len(ordered) / count
    start = np.random.default_rng(seed).random()
    return [ordered[int((start + index) * step)][1] for index in range(count)]


def is_new_bout(timestamp_ns: int, chosen_timestamps_ns: Iterable[int]) -> bool:
    gap_ns = BOUT_GAP_SECONDS * NANOSECONDS_PER_SECOND
    return all(abs(timestamp_ns - other) >= gap_ns for other in chosen_timestamps_ns)


def choose_top_clips(clips: list[ClipEvidence], taken_ids: set[str], count: int) -> list[tuple[int, ClipEvidence]]:
    """(rank, clip) in ranking order, one per bout and at most a few per night."""
    chosen: list[tuple[int, ClipEvidence]] = []
    per_night: dict[str, int] = {}
    for rank, index in enumerate(fused_order(clips), start=1):
        clip = clips[index]
        night = night_of(clip.timestamp_ns)
        if clip.detection_id in taken_ids or per_night.get(night, 0) >= MAX_TOP_CLIPS_PER_NIGHT:
            continue
        if not is_new_bout(clip.timestamp_ns, (other.timestamp_ns for _, other in chosen)):
            continue
        chosen.append((rank, clip))
        per_night[night] = per_night.get(night, 0) + 1
        if len(chosen) == count:
            break
    return chosen


def load_all_evidence(data_directory: Path, rows: dict[str, dict[str, Any]]) -> list[ClipEvidence]:
    return [
        load_clip_evidence(path, rows[path.stem]["timestamp_ns"])
        for path in sorted((data_directory / "scores").glob("*.npz"))
        if path.stem in rows and not used_excluded_node(rows[path.stem])
    ]


def selection_entry(clip: ClipEvidence, row: dict[str, Any], *, source: str, rank: int | None) -> dict[str, Any]:
    return {
        "detection_id": clip.detection_id,
        "source": source,
        "rank": rank,
        "timestamp_ns": clip.timestamp_ns,
        "night": night_of(clip.timestamp_ns),
        "server_label": row["label"],
        "excerpt_start_seconds": clip.excerpt_start_seconds,
        "evidence": {
            name: round(getattr(clip, name), 4)
            for name in ("birdnet_peak", "birdnet_repeats", "yamnet_howl", "yamnet_canid")
        },
    }


def shuffled_items(entries: list[dict[str, Any]], round_number: int, seed: int) -> list[dict[str, Any]]:
    """Mix the entries and give them names that say nothing about where they came from."""
    order = np.random.default_rng(seed).permutation(len(entries))
    return [{"item": f"r{round_number}-{place:03d}", **entries[index]} for place, index in enumerate(order, start=1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIRECTORY)
    arguments = parser.parse_args()
    selection_path = arguments.data_dir / "round1" / "selection.json"
    if (selection_path.parent / "answers.json").exists():
        raise SystemExit("round 1 already has answers; choosing again would detach them from their clips")

    rows = load_detection_rows(arguments.data_dir)
    population = [
        (row["timestamp_ns"], row["id"])
        for row in rows.values()
        if row["label"] == COYOTE_LABEL and row["clip_bytes"] and not used_excluded_node(row)
    ]
    random_ids = systematic_sample(population, RANDOM_CLIP_COUNT, SELECTION_SEED)
    clips = load_all_evidence(arguments.data_dir, rows)
    clips_by_id = {clip.detection_id: clip for clip in clips}
    missing = [detection_id for detection_id in random_ids if detection_id not in clips_by_id]
    if missing:
        raise SystemExit(f"random clips not copied and scored yet: {missing}")
    rank_by_id = {clips[index].detection_id: rank for rank, index in enumerate(fused_order(clips), start=1)}

    entries = [
        selection_entry(clips_by_id[detection_id], rows[detection_id], source="random", rank=rank_by_id[detection_id])
        for detection_id in random_ids
    ]
    entries += [
        selection_entry(clip, rows[clip.detection_id], source="top", rank=rank)
        for rank, clip in choose_top_clips(clips, set(random_ids), TOP_CLIP_COUNT)
    ]
    write_json_atomically(
        selection_path,
        {
            "seed": SELECTION_SEED,
            "random_population": len(population),
            "random_population_definition": "label coyote, audio on disk at the snapshot, test node not used",
            "random_method": "systematic over time order, one random start, equal inclusion probability",
            "ranked_clips": len(clips),
            "items": shuffled_items(entries, 1, SELECTION_SEED),
        },
    )
    print(f"{len(entries)} clips from {len(clips)} scored; random sample from {len(population)}")


if __name__ == "__main__":
    main()
