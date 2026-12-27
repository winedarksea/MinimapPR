#!/usr/bin/env python3
"""Write the audio and spectrograms the review page needs, under names that reveal nothing.

    python -m scripts.coyote_review.build_media --round 1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile
from scipy.signal import resample_poly, stft

from scripts.coyote_review.common import (
    DEFAULT_DATA_DIRECTORY,
    EXCERPT_SECONDS,
    encode_greyscale_png,
    isolate_call_band,
    normalise_for_listening,
    read_clip,
    write_json_atomically,
)

MEDIA_SAMPLE_RATE_HZ = 16_000
SPECTROGRAM_WINDOW_SAMPLES = 1024
SPECTROGRAM_HOP_SAMPLES = 256
SPECTROGRAM_MAX_HZ = 5000.0
# Decibels above each frequency's own median: steady wind goes dark and a faint call stays visible.
SPECTROGRAM_RANGE_DB = (3.0, 27.0)


def spectrogram_png(samples: np.ndarray, sample_rate_hz: int) -> bytes:
    frequencies, _, spectrum = stft(
        samples,
        fs=sample_rate_hz,
        nperseg=SPECTROGRAM_WINDOW_SAMPLES,
        noverlap=SPECTROGRAM_WINDOW_SAMPLES - SPECTROGRAM_HOP_SAMPLES,
    )
    levels_db = 20.0 * np.log10(np.abs(spectrum[frequencies <= SPECTROGRAM_MAX_HZ]) + 1e-9)
    levels_db -= np.median(levels_db, axis=1, keepdims=True)
    low_db, high_db = SPECTROGRAM_RANGE_DB
    pixels = np.clip((levels_db - low_db) / (high_db - low_db), 0.0, 1.0) * 255.0
    return encode_greyscale_png(pixels[::-1].astype(np.uint8))


def build_item(clip_path: Path, media_directory: Path, item: str, excerpt_start_seconds: float) -> dict[str, float | str]:
    samples, sample_rate_hz = read_clip(clip_path)
    for version, audio in (("call", isolate_call_band(samples, sample_rate_hz)), ("raw", samples - samples.mean())):
        audio = resample_poly(audio, MEDIA_SAMPLE_RATE_HZ, sample_rate_hz)
        soundfile.write(
            str(media_directory / f"{item}.{version}.wav"),
            normalise_for_listening(audio),
            MEDIA_SAMPLE_RATE_HZ,
            subtype="PCM_16",
        )
    (media_directory / f"{item}.png").write_bytes(spectrogram_png(samples, sample_rate_hz))
    duration_seconds = samples.size / sample_rate_hz
    start_seconds = max(0.0, min(excerpt_start_seconds, duration_seconds - EXCERPT_SECONDS))
    return {
        "item": item,
        "duration_seconds": round(duration_seconds, 3),
        "excerpt_start_seconds": round(start_seconds, 3),
        "excerpt_end_seconds": round(min(duration_seconds, start_seconds + EXCERPT_SECONDS), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIRECTORY)
    parser.add_argument("--round", type=int, default=1)
    arguments = parser.parse_args()
    round_directory = arguments.data_dir / f"round{arguments.round}"
    selection = json.loads((round_directory / "selection.json").read_text(encoding="utf-8"))
    media_directory = round_directory / "media"
    media_directory.mkdir(parents=True, exist_ok=True)
    items = [
        {
            **build_item(
                arguments.data_dir / "clips" / f"{entry['detection_id']}.wav",
                media_directory,
                entry["item"],
                entry["excerpt_start_seconds"],
            ),
            "detection_id": entry["detection_id"],
        }
        for entry in selection["items"]
    ]
    # The server sends only this list, without the detection ids, so it cannot leak which clips are random
    # or how they ranked.
    write_json_atomically(round_directory / "page_items.json", items)
    print(f"{len(items)} clips ready in {media_directory}")


if __name__ == "__main__":
    main()
