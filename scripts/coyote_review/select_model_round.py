#!/usr/bin/env python3
"""Choose the next clips to hear with the drone/coyote head itself, for use as training data.

Four groups, mixed so the labeller cannot tell them apart:

    coyote   clips BirdNET or the head finds most coyote-like
    drone    clips the head finds most drone-like: at a site without drones these are its mistakes
    novel    clips least like anything heard so far, to widen what "neither" covers
    random   evenly spread over time, so ordinary site sound stays represented

``--embeddings-dir`` holds one ``<detection id>.npy`` per clip: YAMNet frames ``[n, 1024]`` made with
the server's "yamnet" audio profile. The ones in ``scores/`` use another input gain, so the head would
score them differently than it does live.

    python -m scripts.coyote_review.select_model_round --embeddings-dir DIR
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from minimappr.classifiers.onnxruntime_loading import import_onnxruntime
from minimappr.classifiers.yamnet import YAMNET_FRAME_HOP_SECONDS
from scripts.coyote_review.common import DEFAULT_DATA_DIRECTORY, EXCERPT_SECONDS, load_detection_rows, write_json_atomically
from scripts.coyote_review.evidence import ClipEvidence
from scripts.coyote_review.labels import load_labelled_clips
from scripts.coyote_review.select_round1 import (
    MAX_TOP_CLIPS_PER_NIGHT,
    is_new_bout,
    load_all_evidence,
    night_of,
    selection_entry,
    shuffled_items,
    systematic_sample,
)

SELECTION_SEED = 20261227
GROUP_COUNTS = {"coyote": 15, "drone": 20, "novel": 10, "random": 15}
TARGET_LABELS = ("coyote", "drone")
# The server's own bar for believing BirdNET about a coyote (coyote_label_min_score).
BIRDNET_COYOTE_BAR = 0.2
# The server's clip vote: a class must win this share of the frames, and at least two.
VOTE_FRAME_FRACTION = 0.2
VOTE_MIN_FRAMES = 2

FrameScorer = Callable[[np.ndarray], np.ndarray]


def load_head(model_path: Path) -> tuple[FrameScorer, list[str]]:
    session = import_onnxruntime().InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    labels = json.loads(model_path.with_suffix(".metadata.json").read_text(encoding="utf-8"))["labels"]
    return lambda frames: session.run(None, {input_name: frames.astype(np.float32)})[0], labels


def vote_level(frame_probabilities: np.ndarray) -> float:
    """The highest confidence bar at which this class would still have enough frames to label the clip."""
    needed = min(len(frame_probabilities), max(VOTE_MIN_FRAMES, int(np.ceil(VOTE_FRAME_FRACTION * len(frame_probabilities)))))
    return float(np.sort(frame_probabilities)[-needed])


def strongest_excerpt_start(frame_probabilities: np.ndarray) -> float:
    frames_per_excerpt = min(len(frame_probabilities), int(EXCERPT_SECONDS / YAMNET_FRAME_HOP_SECONDS))
    return float(np.argmax(np.convolve(frame_probabilities, np.ones(frames_per_excerpt), "valid")) * YAMNET_FRAME_HOP_SECONDS)


def strongest_from_different_bouts(
    clips: list[ClipEvidence], levels: np.ndarray, taken: set[int], count: int
) -> list[int]:
    """Highest level first, one per bout and at most a few per night: one long sound teaches once.

    A negative level means "not a candidate", so the result can be shorter than ``count``.
    """
    chosen: list[int] = []
    per_night: dict[str, int] = {}
    if count <= 0:
        return chosen
    for index in map(int, np.argsort(-levels, kind="stable")):
        timestamp_ns = clips[index].timestamp_ns
        night = night_of(timestamp_ns)
        if levels[index] < 0.0 or index in taken or per_night.get(night, 0) >= MAX_TOP_CLIPS_PER_NIGHT:
            continue
        if not is_new_bout(timestamp_ns, (clips[other].timestamp_ns for other in chosen)):
            continue
        chosen.append(index)
        per_night[night] = per_night.get(night, 0) + 1
        if len(chosen) == count:
            break
    return chosen


def least_like_heard(clip_embeddings: np.ndarray, heard: Iterable[int], taken: set[int], count: int) -> list[int]:
    """Farthest-point picks: each is the clip least similar to everything heard or picked before it."""
    directions = clip_embeddings - clip_embeddings.mean(axis=0)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True) + 1e-12
    closeness = np.max(directions @ directions[sorted(heard)].T, axis=1)
    chosen: list[int] = []
    for _ in range(count):
        closeness[sorted(taken | set(chosen))] = np.inf
        pick = int(np.argmin(closeness))
        chosen.append(pick)
        closeness = np.maximum(closeness, directions @ directions[pick])
    return chosen


def choose_groups(
    clips: list[ClipEvidence], levels: dict[str, np.ndarray], clip_embeddings: np.ndarray, heard: set[int]
) -> dict[int, str]:
    """clip index -> group"""
    groups: dict[int, str] = {}
    # Confirmed coyotes are the scarcest label, so every clip BirdNET believes is heard, even from one bout.
    birdnet = np.asarray([clip.birdnet_peak for clip in clips])
    believed = [i for i in map(int, np.argsort(-birdnet, kind="stable")) if birdnet[i] >= BIRDNET_COYOTE_BAR and i not in heard]
    groups.update(dict.fromkeys(believed[: GROUP_COUNTS["coyote"]], "coyote"))
    leans_coyote = levels["coyote"] >= levels["drone"]
    orders = {
        "coyote": np.where(leans_coyote, levels["coyote"], -1.0),
        "drone": np.where(leans_coyote, -1.0, levels["drone"]),
    }
    for group, order in orders.items():
        open_places = GROUP_COUNTS[group] - sum(value == group for value in groups.values())
        for index in strongest_from_different_bouts(clips, order, heard | set(groups), open_places):
            groups[index] = group
    known = heard | set(groups)
    for index in least_like_heard(clip_embeddings, known, known, GROUP_COUNTS["novel"]):
        groups[index] = "novel"
    unheard = [(clip.timestamp_ns, str(i)) for i, clip in enumerate(clips) if i not in heard and i not in groups]
    for index in systematic_sample(unheard, GROUP_COUNTS["random"], SELECTION_SEED):
        groups[int(index)] = "random"
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIRECTORY)
    parser.add_argument("--embeddings-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("data/models/drone_head.onnx"))
    parser.add_argument("--round", type=int, default=2)
    arguments = parser.parse_args()
    round_directory = arguments.data_dir / f"round{arguments.round}"
    if (round_directory / "answers.json").exists():
        raise SystemExit(f"round {arguments.round} already has answers; choosing again would detach them from their clips")

    rows = load_detection_rows(arguments.data_dir)
    all_clips = load_all_evidence(arguments.data_dir, rows)
    clips = [clip for clip in all_clips if (arguments.embeddings_dir / f"{clip.detection_id}.npy").exists()]
    if len(clips) < len(all_clips):
        print(f"{len(all_clips) - len(clips)} of {len(all_clips)} clips have no embeddings and are left out")
    score_frames, labels = load_head(arguments.model)
    frames = [np.load(arguments.embeddings_dir / f"{clip.detection_id}.npy") for clip in clips]
    probabilities = np.split(score_frames(np.concatenate(frames)), np.cumsum([len(f) for f in frames])[:-1])
    levels = {
        label: np.asarray([vote_level(p[:, labels.index(label)]) for p in probabilities]) for label in TARGET_LABELS
    }
    heard_ids = {clip.detection_id for clip in load_labelled_clips(arguments.data_dir)}
    heard = {index for index, clip in enumerate(clips) if clip.detection_id in heard_ids}
    wanted = sum(GROUP_COUNTS.values())
    if len(clips) - len(heard) < wanted:
        raise SystemExit(f"only {len(clips) - len(heard)} unheard clips are left, and a round needs {wanted}")
    groups = choose_groups(clips, levels, np.stack([f.mean(axis=0) for f in frames]), heard)

    entries = []
    for index, group in groups.items():
        clip = clips[index]
        if group == "drone":
            start = strongest_excerpt_start(probabilities[index][:, labels.index(group)])
            clip = dataclasses.replace(clip, excerpt_start_seconds=start)
        level = max(levels[label][index] for label in TARGET_LABELS)
        entries.append(
            {
                **selection_entry(clip, rows[clip.detection_id], source=f"model_{group}", rank=None),
                "ranker_score": float(level),
                "model_levels": {label: round(float(levels[label][index]), 4) for label in TARGET_LABELS},
            }
        )
    write_json_atomically(
        round_directory / "selection.json",
        {"seed": SELECTION_SEED, "items": shuffled_items(entries, arguments.round, SELECTION_SEED)},
    )
    print({group: sum(value == group for value in groups.values()) for group in GROUP_COUNTS})


if __name__ == "__main__":
    main()
