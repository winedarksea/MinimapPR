#!/usr/bin/env python3
"""Recompute coyote evidence from copied clips: YAMNet frames and BirdNET without its location filter.

Each clip is scored twice, as recorded and with only the call band kept. Wind dominates the level
of most clips, and both models see a level-dependent spectrogram, so a faint call can be visible in
only one of the two. Results are per frame, because a clip average hides a two-second howl.

    python -m scripts.coyote_review.score_clips [--shard 0/2]

Safe to stop and rerun: finished clips are skipped.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from minimappr.classifiers.birdnet import BirdNETClassifier
from minimappr.classifiers.yamnet import prepare_waveform_for_yamnet
from minimappr.classifiers.yamnet_model import load_bundled_yamnet_model, yamnet_model_asset_directory
from scripts.coyote_review.common import DEFAULT_DATA_DIRECTORY, isolate_call_band, read_clip

YAMNET_RATE_HZ = 16_000
BIRDNET_RATE_HZ = 48_000
BIRDNET_OVERLAP_SECONDS = 1.5
BIRDNET_THREADS = 2
YAMNET_CANID_CLASSES = ("Dog", "Bark", "Yip", "Howl", "Bow-wow", "Growling", "Whimper (dog)", "Canidae, dogs, wolves")
BIRDNET_SPECIES = ("Canis latrans_Coyote", "Canis lupus_Gray Wolf", "Dog_Dog")


class ClipScorer:
    def __init__(self) -> None:
        self._yamnet = load_bundled_yamnet_model()
        with (yamnet_model_asset_directory() / "assets" / "yamnet_class_map.csv").open(encoding="utf-8") as stream:
            names = [row["display_name"] for row in csv.DictReader(stream)]
        self._canid_columns = [names.index(name) for name in YAMNET_CANID_CLASSES]
        # No latitude or longitude: that is what turns off the filter that removes coyotes here.
        self._birdnet = BirdNETClassifier(
            min_confidence=0.0, overlap_duration_s=BIRDNET_OVERLAP_SECONDS, direct_num_threads=BIRDNET_THREADS
        )._direct
        if self._birdnet is None:
            raise RuntimeError("BirdNET direct inference is unavailable, so per-segment coyote scores cannot be read")
        # Score only the wanted species: the wrapper otherwise returns each segment's top five.
        self.birdnet_species = [name for name in BIRDNET_SPECIES if name in self._birdnet._species]
        if BIRDNET_SPECIES[0] not in self.birdnet_species:
            raise RuntimeError("This BirdNET model has no coyote class")
        self._birdnet._allowed_indices = np.asarray([self._birdnet._species.index(n) for n in self.birdnet_species])

    def score(self, samples: np.ndarray, sample_rate_hz: int) -> dict[str, np.ndarray]:
        evidence: dict[str, np.ndarray] = {}
        for version, audio in (("raw", samples), ("band", isolate_call_band(samples, sample_rate_hz))):
            waveform = resample_poly(audio, YAMNET_RATE_HZ, sample_rate_hz).astype(np.float32)
            scores, embeddings, _ = self._yamnet(prepare_waveform_for_yamnet(waveform))
            evidence[f"yamnet_{version}"] = scores.numpy()[:, self._canid_columns].astype(np.float32)
            evidence[f"embedding_{version}"] = embeddings.numpy().astype(np.float16)
            rows = self._birdnet.predict_rows(resample_poly(audio, BIRDNET_RATE_HZ, sample_rate_hz).astype(np.float32))
            starts = sorted({row["start_time"] for row in rows})
            matrix = np.zeros((len(starts), len(self.birdnet_species)), np.float32)
            for row in rows:
                matrix[starts.index(row["start_time"]), self.birdnet_species.index(row["species_name"])] = row["confidence"]
            evidence[f"birdnet_{version}"] = matrix
            evidence["birdnet_starts"] = np.asarray(starts, np.float32)
        return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIRECTORY)
    parser.add_argument("--shard", default="0/1", help="i/n: score every n-th clip, starting at i")
    arguments = parser.parse_args()
    shard_index, shard_count = map(int, arguments.shard.split("/"))
    output_directory = arguments.data_dir / "scores"
    output_directory.mkdir(parents=True, exist_ok=True)
    scorer = ClipScorer()
    clip_paths = sorted((arguments.data_dir / "clips").glob("*.wav"))[shard_index::shard_count]
    for done, clip_path in enumerate(clip_paths, start=1):
        output_path = output_directory / f"{clip_path.stem}.npz"
        if output_path.exists():
            continue
        samples, sample_rate_hz = read_clip(clip_path)
        if samples.size < sample_rate_hz:
            print(f"{clip_path.name}: under one second, skipped", flush=True)
            continue
        temporary_path = output_path.with_suffix(".tmp")
        with temporary_path.open("wb") as stream:
            np.savez(stream, **scorer.score(samples, sample_rate_hz))
        os.replace(temporary_path, output_path)
        if done % 100 == 0:
            print(f"{done}/{len(clip_paths)}", flush=True)
    print("finished", len(clip_paths), flush=True)


if __name__ == "__main__":
    main()
