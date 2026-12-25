"""Noise scores of the cross-channel similarity check, for setting its thresholds.

The check runs on every frame of independent noise per microphone (the trigger
gate's quiet, white and rain backgrounds), whether or not the frame would
trigger, so the distribution is wider than what the live trigger sees. All
pairs get the array's longest lag: the worst case for noise. ``--frame-ms``
over 80 measures long uploads, scored at their loudest part.

    python scripts/measure_cross_channel_similarity_noise.py --hours 4 --array 4@0.15 --array 8@6
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from minimappr.core.cross_channel_similarity import (
    LAG_CLASS_MAX_SECONDS,
    MINIMUM_PAIR_LAG_SECONDS,
    SIMILARITY_BANDS,
    SIMILARITY_WINDOW_SECONDS,
    SLOWEST_SOUND_SPEED_MPS,
    decide_same_sound,
    similarity_window_bounds,
)
from minimappr.core.ingest_same_sound_gate import hold_seconds_for_crossing
from minimappr.sim.synthetic_noise_backgrounds import (
    DEFAULT_SAMPLE_RATE_HZ,
    QUIET_BACKGROUND,
    RAIN_BACKGROUND,
    Background,
    render_background,
)
from minimappr.sim.trigger_noise_replay import pcm16_received

BACKGROUNDS = {
    "quiet": QUIET_BACKGROUND,
    "white": Background("white", broadband_noise_rms=1.0e-3),
    "rain": RAIN_BACKGROUND,
}
CHUNK_SECONDS = 20
SECONDS_PER_HOUR = 3600.0
QUANTILES = (0.5, 0.999, 0.99999)


def noise_scores(task: tuple[int, float, str, int, float, int]) -> np.ndarray:
    """Frames x bands scores of one worker's share."""
    channel_count, spacing_m, background_name, seed, seconds, frame_samples = task
    rng = np.random.default_rng(seed)
    lag_seconds = max(spacing_m / SLOWEST_SOUND_SPEED_MPS, MINIMUM_PAIR_LAG_SECONDS)
    lags = np.full((channel_count, channel_count), lag_seconds)
    hold_seconds = hold_seconds_for_crossing(lag_seconds)
    # The longest window reaches this far back before the frame it scores.
    lead_samples = int(SIMILARITY_WINDOW_SECONDS * DEFAULT_SAMPLE_RATE_HZ)
    history = np.zeros((channel_count, 0), dtype=np.float32)
    scores = []
    for _ in range(max(1, round(seconds / CHUNK_SECONDS))):
        chunk = render_background(BACKGROUNDS[background_name], channel_count, CHUNK_SECONDS * DEFAULT_SAMPLE_RATE_HZ, rng)
        audio = np.concatenate([history, pcm16_received(chunk)], axis=1)
        frame_start = lead_samples
        while frame_start + frame_samples <= audio.shape[1]:
            heard = audio[:, frame_start - lead_samples : frame_start + frame_samples]
            start, end = similarity_window_bounds(
                heard, DEFAULT_SAMPLE_RATE_HZ, lead_samples, lead_samples + frame_samples, hold_seconds
            )
            scores.append(decide_same_sound(heard[:, start:end], DEFAULT_SAMPLE_RATE_HZ, lags).band_scores)
            frame_start += frame_samples
        history = audio[:, frame_start - lead_samples :]
    return np.array(scores, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hours", type=float, default=4.0, help="noise per array and background")
    parser.add_argument("--array", action="append", required=True, help="<microphones>@<spacing in metres>")
    parser.add_argument("--background", action="append", choices=sorted(BACKGROUNDS))
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--frame-ms", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20_000)
    arguments = parser.parse_args()
    frame_samples = arguments.frame_ms * DEFAULT_SAMPLE_RATE_HZ // 1000
    with ProcessPoolExecutor(arguments.workers) as pool:
        for array in arguments.array:
            channels, spacing = array.split("@")
            for background in arguments.background or list(BACKGROUNDS):
                share = arguments.hours * SECONDS_PER_HOUR / arguments.workers
                tasks = [
                    (int(channels), float(spacing), background, arguments.seed + worker, share, frame_samples)
                    for worker in range(arguments.workers)
                ]
                scores = np.concatenate(list(pool.map(noise_scores, tasks)))
                row = {
                    "array": array,
                    "background": background,
                    "frame_ms": arguments.frame_ms,
                    "hours": round(len(scores) * frame_samples / DEFAULT_SAMPLE_RATE_HZ / SECONDS_PER_HOUR, 2),
                    "lag_classes_s": LAG_CLASS_MAX_SECONDS,
                }
                for index, band in enumerate(SIMILARITY_BANDS):
                    row[band.name] = {
                        **{f"p{100 * q:g}": round(float(np.quantile(scores[:, index], q)), 3) for q in QUANTILES},
                        "max": round(float(scores[:, index].max()), 3),
                    }
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
