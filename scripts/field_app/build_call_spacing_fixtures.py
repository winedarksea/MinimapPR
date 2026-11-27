#!/usr/bin/env python3
"""Build the call-spacing fixtures: N copies of one isolated call at fixed
onset intervals, plus a two-species alternation, with a truth JSON.

One call is cut from each of ``amcr_caw_xc682428.wav`` (American Crow) and
``blja_call_xc935610.wav`` (Blue Jay) in ``tests/fixtures/field_audio/`` by
energy-envelope segmentation (frame RMS in dB; threshold relative to the
clip's noise floor; dips inside a note bridged; the loudest single note
with quiet on both sides wins). Each copy is sample-identical, so the only variable left
is the spacing.

``gap`` here is the **onset-to-onset interval**, the quantity the phone's
window scheduler and onset matcher see (window spacing is 1.5 s between
trigger-anchored windows). The silence between calls is the interval minus
the call length; both are in the truth JSON.

Output (not committed): ``~/.cache/minimappr/field_fixtures/call_spacing_v1/``
(``$MINIMAPPR_FIELD_FIXTURE_CACHE`` overrides the cache root) holding the
WAVs and ``truth.json``. ``play_test_calls.py --sources call_spacing`` reads
that JSON.

Examples:
  build_call_spacing_fixtures.py
  build_call_spacing_fixtures.py --calls-per-clip 5 --output-dir /tmp/cs
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from field_test_playlist import (
    CALL_SPACING_TRUTH_FILENAME, FIXTURE_DIRECTORY, FIXTURE_MANIFEST_PATH, default_call_spacing_directory,
)

TRUTH_FORMAT_VERSION = 1
PCM_16_BIT_FULL_SCALE = 32768.0
PCM_16_BIT_SAMPLE_WIDTH_BYTES = 2
DEFAULT_ONSET_INTERVALS_S = (0.7, 1.2, 1.8, 3.0)
DEFAULT_CALLS_PER_CLIP = 4
DEFAULT_ALTERNATION_INTERVAL_S = 1.8
DEFAULT_LEAD_IN_SILENCE_S = 0.5
DEFAULT_TAIL_SILENCE_S = 1.0
# (short code used in file names, fixture file name)
SOURCE_CALLS = (("amcr", "amcr_caw_xc682428.wav"), ("blja", "blja_call_xc935610.wav"))


@dataclass(frozen=True)
class SegmentationConfig:
    """Energy-envelope call segmentation. dB values are frame-RMS dBFS."""

    frame_s: float = 0.005
    # Noise floor = this percentile of frame energies (calls are a minority of frames).
    noise_floor_percentile: float = 20.0
    threshold_above_floor_db: float = 18.0
    # Never let a quiet clip push the threshold this far below its peak.
    maximum_threshold_below_peak_db: float = 30.0
    # Bridges dips inside one note. Kept below the jay's ~0.12 s note gap on
    # purpose: its double-note "jeer" is ~0.59 s long, which at a 0.7 s onset
    # interval leaves a 0.115 s inter-call gap, the same as the gap inside the
    # call, so "4 calls" would be indistinguishable from 8 evenly spaced
    # notes. One note (~0.2-0.4 s) makes every interval unambiguous.
    merge_gap_s: float = 0.05
    minimum_call_s: float = 0.08
    # Must stay well below the shortest onset interval (0.7 s) to leave silence.
    maximum_call_s: float = 0.45
    # Sub-threshold audio needed on each side; must stay below the jay's note
    # gap or no single note qualifies. Pre/post roll never reach the neighbour.
    minimum_isolation_s: float = 0.1
    # Kept before the threshold crossing so the true leading edge is not clipped.
    pre_roll_s: float = 0.02
    # Kept after the last above-threshold frame (decay / reverb tail).
    post_roll_s: float = 0.05
    fade_in_s: float = 0.005
    fade_out_s: float = 0.03


@dataclass(frozen=True)
class CutCall:
    code: str
    source_file: str
    common_name: str
    scientific_name: str | None
    sample_rate_hz: int
    samples: np.ndarray  # float in [-1, 1], pre-roll + call + post-roll
    onset_in_cut_s: float  # threshold crossing inside ``samples``
    call_duration_s: float  # above-threshold extent
    source_onset_s: float
    source_end_s: float
    threshold_dbfs: float
    noise_floor_dbfs: float
    peak_frame_dbfs: float

    def summary(self) -> dict:
        fields = asdict(self)
        fields.pop("samples")
        fields["cut_duration_s"] = len(self.samples) / self.sample_rate_hz
        return fields


def read_mono_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != PCM_16_BIT_SAMPLE_WIDTH_BYTES:
            raise ValueError(f"{path.name}: expected 16-bit PCM")
        channel_count, sample_rate_hz = handle.getnchannels(), handle.getframerate()
        samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(np.float64) / PCM_16_BIT_FULL_SCALE
    if channel_count > 1:
        samples = samples.reshape(-1, channel_count).mean(axis=1)
    return samples, sample_rate_hz


def write_mono_wav(path: Path, samples: np.ndarray, sample_rate_hz: int) -> None:
    pcm = np.clip(np.round(samples * PCM_16_BIT_FULL_SCALE), -PCM_16_BIT_FULL_SCALE, PCM_16_BIT_FULL_SCALE - 1).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(PCM_16_BIT_SAMPLE_WIDTH_BYTES)
        handle.setframerate(sample_rate_hz)
        handle.writeframes(pcm.tobytes())


def frame_energy_dbfs(samples: np.ndarray, frame_length: int) -> np.ndarray:
    frame_count = len(samples) // frame_length
    frames = samples[: frame_count * frame_length].reshape(frame_count, frame_length)
    return 10.0 * np.log10(np.mean(frames**2, axis=1) + 1e-12)


def above_threshold_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) frame runs where ``mask`` is true."""
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist()))


def merge_close_runs(runs: list[tuple[int, int]], merge_gap_frames: int) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in runs:
        if merged and start - merged[-1][1] <= merge_gap_frames:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def segment_isolated_call(samples: np.ndarray, sample_rate_hz: int, config: SegmentationConfig) -> dict:
    """The loudest isolated above-threshold segment, in samples, with the
    threshold that defined it. Raises when no segment qualifies, rather than
    falling back to a heuristic cut."""
    frame_length = max(1, int(round(config.frame_s * sample_rate_hz)))
    energy = frame_energy_dbfs(samples, frame_length)
    noise_floor = float(np.percentile(energy, config.noise_floor_percentile))
    peak = float(energy.max())
    threshold = max(noise_floor + config.threshold_above_floor_db, peak - config.maximum_threshold_below_peak_db)
    runs = merge_close_runs(above_threshold_runs(energy > threshold), int(round(config.merge_gap_s / config.frame_s)))
    isolation_frames = int(round(config.minimum_isolation_s / config.frame_s))
    candidates = []
    for index, (start, end) in enumerate(runs):
        duration_s = (end - start) * config.frame_s
        if not config.minimum_call_s <= duration_s <= config.maximum_call_s:
            continue
        quiet_before = start if index == 0 else start - runs[index - 1][1]
        quiet_after = len(energy) - end if index == len(runs) - 1 else runs[index + 1][0] - end
        if quiet_before < isolation_frames or quiet_after < isolation_frames:
            continue
        candidates.append((float(energy[start:end].max()), start, end))
    if not candidates:
        raise ValueError(f"no isolated call: {len(runs)} segments above {threshold:.1f} dBFS, none {config.minimum_call_s}-{config.maximum_call_s} s with {config.minimum_isolation_s} s quiet each side")
    segment_peak, start, end = max(candidates)
    return {
        "onset_sample": start * frame_length, "end_sample": end * frame_length,
        "threshold_dbfs": threshold, "noise_floor_dbfs": noise_floor, "peak_frame_dbfs": segment_peak,
    }


def apply_fades(samples: np.ndarray, sample_rate_hz: int, config: SegmentationConfig) -> np.ndarray:
    shaped = samples.copy()
    fade_in = min(len(shaped), int(round(config.fade_in_s * sample_rate_hz)))
    fade_out = min(len(shaped), int(round(config.fade_out_s * sample_rate_hz)))
    if fade_in:
        shaped[:fade_in] *= np.linspace(0.0, 1.0, fade_in, endpoint=False)
    if fade_out:
        shaped[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)
    return shaped


def cut_isolated_call(code: str, path: Path, common_name: str, scientific_name: str | None, config: SegmentationConfig) -> CutCall:
    samples, sample_rate_hz = read_mono_wav(path)
    segment = segment_isolated_call(samples, sample_rate_hz, config)
    cut_start = max(0, segment["onset_sample"] - int(round(config.pre_roll_s * sample_rate_hz)))
    cut_end = min(len(samples), segment["end_sample"] + int(round(config.post_roll_s * sample_rate_hz)))
    return CutCall(
        code=code, source_file=path.name, common_name=common_name, scientific_name=scientific_name, sample_rate_hz=sample_rate_hz,
        samples=apply_fades(samples[cut_start:cut_end], sample_rate_hz, config),
        onset_in_cut_s=(segment["onset_sample"] - cut_start) / sample_rate_hz,
        call_duration_s=(segment["end_sample"] - segment["onset_sample"]) / sample_rate_hz,
        source_onset_s=segment["onset_sample"] / sample_rate_hz, source_end_s=segment["end_sample"] / sample_rate_hz,
        threshold_dbfs=segment["threshold_dbfs"], noise_floor_dbfs=segment["noise_floor_dbfs"], peak_frame_dbfs=segment["peak_frame_dbfs"],
    )


@dataclass(frozen=True)
class SequenceLayout:
    lead_in_silence_s: float = DEFAULT_LEAD_IN_SILENCE_S
    tail_silence_s: float = DEFAULT_TAIL_SILENCE_S


def build_sequence(calls: list[CutCall], onset_interval_s: float, layout: SequenceLayout) -> tuple[np.ndarray, list[float]]:
    """Calls placed so their onsets (threshold crossings) fall exactly
    ``onset_interval_s`` apart; returns the audio and each onset in seconds
    from the WAV start."""
    sample_rate_hz = calls[0].sample_rate_hz
    longest_cut = max(call.samples.size - int(round(call.onset_in_cut_s * sample_rate_hz)) for call in calls)
    first_onset = int(round(layout.lead_in_silence_s * sample_rate_hz))
    interval = int(round(onset_interval_s * sample_rate_hz))
    total = first_onset + interval * (len(calls) - 1) + longest_cut + int(round(layout.tail_silence_s * sample_rate_hz))
    audio = np.zeros(total)
    onsets_s = []
    for index, call in enumerate(calls):
        onset = first_onset + index * interval
        start = onset - int(round(call.onset_in_cut_s * sample_rate_hz))
        if index and start < previous_end:
            raise ValueError(f"onset interval {onset_interval_s} s is shorter than the {call.code} cut; calls would overlap")
        audio[start:start + call.samples.size] += call.samples
        previous_end = start + call.samples.size
        onsets_s.append(onset / sample_rate_hz)
    return audio, onsets_s


def interval_label(onset_interval_s: float) -> str:
    return f"{int(round(onset_interval_s * 1000)):04d}ms"


def clip_truth(file_name: str, calls: list[CutCall], onsets_s: list[float], onset_interval_s: float, duration_s: float, kind: str) -> dict:
    species = list(dict.fromkeys(call.common_name for call in calls))
    return {
        "file": file_name, "kind": kind,
        "expected_common_name": calls[0].common_name, "expected_scientific_name": calls[0].scientific_name,
        "expected_species": species,
        "call_count": len(calls), "onset_interval_s": onset_interval_s,
        "onset_offsets_s": [round(onset, 6) for onset in onsets_s],
        "call_species": [call.common_name for call in calls],
        "silence_between_calls_s": [round(onset_interval_s - call.call_duration_s, 6) for call in calls[:-1]],
        "duration_s": duration_s,
    }


def manifest_names() -> dict[str, tuple[str, str | None]]:
    import tomllib

    manifest = tomllib.loads(FIXTURE_MANIFEST_PATH.read_text())
    return {clip["file"]: (clip["species"], clip.get("scientific_name")) for clip in manifest["clip"]}


def build_fixtures(
    output_directory: Path,
    segmentation: SegmentationConfig = SegmentationConfig(),
    layout: SequenceLayout = SequenceLayout(),
    onset_intervals_s: tuple[float, ...] = DEFAULT_ONSET_INTERVALS_S,
    calls_per_clip: int = DEFAULT_CALLS_PER_CLIP,
    alternation_interval_s: float = DEFAULT_ALTERNATION_INTERVAL_S,
    source_directory: Path = FIXTURE_DIRECTORY,
) -> dict:
    names = manifest_names()
    cuts = [cut_isolated_call(code, source_directory / file, *names[file], segmentation) for code, file in SOURCE_CALLS]
    if len({cut.sample_rate_hz for cut in cuts}) != 1:
        raise ValueError("source calls have different sample rates")
    sample_rate_hz = cuts[0].sample_rate_hz
    output_directory.mkdir(parents=True, exist_ok=True)
    clips = []

    def emit(file_name: str, calls: list[CutCall], interval_s: float, kind: str) -> None:
        audio, onsets = build_sequence(calls, interval_s, layout)
        write_mono_wav(output_directory / file_name, audio, sample_rate_hz)
        clips.append(clip_truth(file_name, calls, onsets, interval_s, audio.size / sample_rate_hz, kind))

    for cut in cuts:
        for interval_s in onset_intervals_s:
            emit(f"{cut.code}_x{calls_per_clip}_{interval_label(interval_s)}.wav", [cut] * calls_per_clip, interval_s, "repeat")
    alternating = [cuts[index % len(cuts)] for index in range(calls_per_clip)]
    codes = "_".join(cut.code for cut in cuts)
    emit(f"alt_{codes}_x{calls_per_clip}_{interval_label(alternation_interval_s)}.wav", alternating, alternation_interval_s, "alternation")

    truth = {
        "format_version": TRUTH_FORMAT_VERSION,
        "description": "onset_offsets_s are seconds from WAV start to each call's energy-threshold crossing; onset_interval_s is onset-to-onset",
        "sample_rate_hz": sample_rate_hz,
        "segmentation": asdict(segmentation),
        "layout": asdict(layout),
        "source_calls": [cut.summary() for cut in cuts],
        "clips": clips,
    }
    (output_directory / CALL_SPACING_TRUTH_FILENAME).write_text(json.dumps(truth, indent=2) + "\n")
    return truth


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=None, help="default: the field fixture cache's call_spacing_v1")
    parser.add_argument("--calls-per-clip", type=int, default=DEFAULT_CALLS_PER_CLIP)
    parser.add_argument("--intervals-s", default=",".join(str(value) for value in DEFAULT_ONSET_INTERVALS_S), help="comma list of onset-to-onset intervals")
    parser.add_argument("--alternation-interval-s", type=float, default=DEFAULT_ALTERNATION_INTERVAL_S)
    arguments = parser.parse_args()
    output_directory = arguments.output_dir or default_call_spacing_directory()
    intervals = tuple(float(value) for value in arguments.intervals_s.split(",") if value.strip())
    truth = build_fixtures(output_directory, onset_intervals_s=intervals, calls_per_clip=arguments.calls_per_clip,
                           alternation_interval_s=arguments.alternation_interval_s)
    for cut in truth["source_calls"]:
        print(f"cut {cut['code']}: {cut['source_file']} {cut['source_onset_s']:.3f}-{cut['source_end_s']:.3f} s "
              f"(call {cut['call_duration_s']:.3f} s, threshold {cut['threshold_dbfs']:.1f} dBFS, floor {cut['noise_floor_dbfs']:.1f})")
    for clip in truth["clips"]:
        print(f"{clip['file']:32s} {clip['call_count']} calls, onsets {', '.join(f'{onset:.3f}' for onset in clip['onset_offsets_s'])} s")
    print(f"truth: {output_directory / CALL_SPACING_TRUTH_FILENAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
