"""Turn per-frame model output into clip-level evidence, a ranking order and the seconds worth hearing.

Ranks only say which clips to hear first. They are not probabilities of a coyote.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minimappr.classifiers.yamnet import YAMNET_FRAME_HOP_SECONDS, YAMNET_FRAME_WINDOW_SECONDS
from scripts.coyote_review.common import EXCERPT_SECONDS, NANOSECONDS_PER_SECOND

BIRDNET_SEGMENT_SECONDS = 3.0
BIRDNET_COYOTE_COLUMN = 0
YAMNET_HOWL_COLUMN = 3
_TIMELINE_STEP_SECONDS = 0.25

# A howling group usually calls again within minutes, so evidence in neighbouring clips counts.
BOUT_NEIGHBOUR_SECONDS = 15 * 60.0
_REPEATED_SEGMENTS = 3

# Reciprocal rank fusion. BirdNET leads because, with a real chorus mixed into this server's own
# wind, it still stood out at -3 to -9 dB while YAMNet's howl score had already gone at -3 dB.
FUSION_WEIGHTS = {"birdnet_peak": 3.0, "birdnet_repeats": 1.5, "yamnet_howl": 2.0, "yamnet_canid": 2.0, "bout": 1.0}
_FUSION_RANK_OFFSET = 20.0


@dataclass(frozen=True)
class ClipEvidence:
    detection_id: str
    timestamp_ns: int
    birdnet_peak: float
    birdnet_repeats: float
    yamnet_howl: float
    yamnet_canid: float
    excerpt_start_seconds: float
    # Call-band YAMNet embedding averaged over the excerpt only: a 30 s average is mostly wind.
    excerpt_embedding: np.ndarray


def _windowed_track(values: np.ndarray, starts: np.ndarray, window_seconds: float, times: np.ndarray) -> np.ndarray:
    track = np.zeros(times.size)
    for value, start in zip(values, starts):
        inside = (times >= start) & (times < start + window_seconds)
        track[inside] = np.maximum(track[inside], value)
    return track


def load_clip_evidence(scores_path: Path, timestamp_ns: int) -> ClipEvidence:
    with np.load(scores_path) as stored:
        birdnet = np.maximum(stored["birdnet_raw"], stored["birdnet_band"])[:, BIRDNET_COYOTE_COLUMN]
        yamnet = np.maximum(stored["yamnet_raw"], stored["yamnet_band"])
        birdnet_starts = stored["birdnet_starts"]
        embedding = stored["embedding_band"].astype(np.float32)
    howl, canid = yamnet[:, YAMNET_HOWL_COLUMN], yamnet.max(axis=1)
    frame_starts = np.arange(len(yamnet)) * YAMNET_FRAME_HOP_SECONDS

    clip_seconds = max(float(frame_starts[-1]) + YAMNET_FRAME_WINDOW_SECONDS, EXCERPT_SECONDS)
    times = np.arange(0.0, clip_seconds, _TIMELINE_STEP_SECONDS)
    track = _windowed_track(birdnet, birdnet_starts, BIRDNET_SEGMENT_SECONDS, times)
    track += _windowed_track(canid, frame_starts, YAMNET_FRAME_WINDOW_SECONDS, times)
    excerpt_steps = int(EXCERPT_SECONDS / _TIMELINE_STEP_SECONDS)
    window_sums = np.convolve(track, np.ones(excerpt_steps), "valid")
    excerpt_start = float(np.argmax(window_sums)) * _TIMELINE_STEP_SECONDS
    in_excerpt = (frame_starts + YAMNET_FRAME_WINDOW_SECONDS > excerpt_start) & (
        frame_starts < excerpt_start + EXCERPT_SECONDS
    )
    return ClipEvidence(
        detection_id=scores_path.stem,
        timestamp_ns=timestamp_ns,
        birdnet_peak=float(birdnet.max()),
        birdnet_repeats=float(np.sort(birdnet)[-_REPEATED_SEGMENTS:].mean()),
        yamnet_howl=float(howl.max()),
        yamnet_canid=float(canid.max()),
        excerpt_start_seconds=excerpt_start,
        excerpt_embedding=embedding[in_excerpt].mean(axis=0),
    )


def neighbour_support(clips: list[ClipEvidence]) -> np.ndarray:
    """Best BirdNET evidence among other clips close in time to each clip."""
    times = np.asarray([clip.timestamp_ns / NANOSECONDS_PER_SECOND for clip in clips])
    peaks = np.asarray([clip.birdnet_peak for clip in clips])
    support = np.zeros(len(clips))
    for index, time_seconds in enumerate(times):
        near = np.abs(times - time_seconds) <= BOUT_NEIGHBOUR_SECONDS
        near[index] = False
        support[index] = peaks[near].max() if near.any() else 0.0
    return support


def fused_order(clips: list[ClipEvidence]) -> list[int]:
    """Clip indices, strongest combined evidence first."""
    columns = {name: np.asarray([getattr(clip, name) for clip in clips]) for name in FUSION_WEIGHTS if name != "bout"}
    # A quiet clip beside a loud one is worth hearing only if it has some evidence itself.
    columns["bout"] = neighbour_support(clips) * columns["birdnet_peak"]
    fused = np.zeros(len(clips))
    for name, weight in FUSION_WEIGHTS.items():
        ranks = np.argsort(np.argsort(-columns[name], kind="stable"), kind="stable")
        fused += weight / (_FUSION_RANK_OFFSET + ranks)
    return [int(index) for index in np.argsort(-fused, kind="stable")]
