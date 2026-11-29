#!/usr/bin/env python3
"""Gate for `classifier_render_f32le_enabled` (use-case plan 4E).

Question: does handing BirdNET / YAMNet the float render (f32le) instead of
the legacy 16-bit re-quantised render (round(x * 32767) / 32768, what the
sidecar sent before 4E) leave their outputs unchanged or better?

Each clip is peak-normalised and played at several levels; the faint levels
model a distant source on a 24-bit node (wire mode 2) or a beamformed sum,
where the server's 16-bit step is the only quantisation. Per backend and
level it reports top-1 agreement (f32 vs pcm16), the score delta of the f32
top-1 label, and how often f32 scores the clip's reference label (the f32
label at the loudest level) at least as high as pcm16. It also reports the
wire cost: base64 bytes per 30 s render and decode time.

Bar (fixed before measuring): top-1 agreement >= MIN_TOP1_AGREEMENT at the
loud level, and at every level the reference-label score is not worse on
average (mean delta >= -MAX_MEAN_REFERENCE_SCORE_LOSS).

    python scripts/classifier_render_f32le_gate.py [--json out.json]

Models and the drone dataset are git-ignored: read from the main checkout via
MINIMAPPR_GATE_MODELS_DIR / MINIMAPPR_GATE_DRONE_DATASET_DIR.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from minimappr.utils.audio import read_wav_mono  # noqa: E402
from minimappr.utils.pcm_sample_codec import PcmSampleEncoding, decode_pcm_samples, encode_pcm_samples  # noqa: E402

MAIN_CHECKOUT = Path("/Users/colincatlin/Documents-NoCloud/MinimapPR")
MODELS_DIR = Path(os.environ.get("MINIMAPPR_GATE_MODELS_DIR", MAIN_CHECKOUT / "data" / "models"))
DRONE_DATASET_DIR = Path(
    os.environ.get("MINIMAPPR_GATE_DRONE_DATASET_DIR", MAIN_CHECKOUT / "drone_dataset" / "wav")
)
FIELD_AUDIO_DIR = REPOSITORY_ROOT / "tests" / "fixtures" / "field_audio"
LEVELS_DB_BELOW_PEAK_NORMALISED = (0.0, -30.0, -50.0, -70.0)
PEAK_NORMALISED_AMPLITUDE = 0.5
DATASET_FILES_PER_CLASS = {"coyote": 3, "drone": 3, "ambient": 2}
LEGACY_PCM16_ENCODE_SCALE = 32767.0
RENDER_SECONDS_FOR_WIRE_COST = 30.0
RENDER_SAMPLE_RATE_HZ = 48_000
MIN_TOP1_AGREEMENT = 0.9
MAX_MEAN_REFERENCE_SCORE_LOSS = 0.01


def legacy_pcm16_round_trip(samples: np.ndarray) -> np.ndarray:
    """What the helper decoded before 4E: sidecar round(x*32767), helper /32768."""
    levels = np.round(np.clip(samples, -1.0, 1.0) * LEGACY_PCM16_ENCODE_SCALE).astype("<i2")
    return levels.astype(np.float32) / np.float32(32768.0)


def gate_clips(dataset_files_per_class: dict[str, int]) -> list[tuple[str, np.ndarray, int]]:
    paths = sorted(FIELD_AUDIO_DIR.glob("*.wav"))
    for class_name, count in dataset_files_per_class.items():
        class_dir = DRONE_DATASET_DIR / class_name
        if class_dir.is_dir():
            paths += sorted(class_dir.glob("*.wav"))[:count]
    clips = []
    for path in paths:
        samples, sample_rate_hz = read_wav_mono(path)
        peak = float(np.max(np.abs(samples))) or 1.0
        clips.append((f"{path.parent.name}/{path.name}", samples * (PEAK_NORMALISED_AMPLITUDE / peak), sample_rate_hz))
    return clips


def build_backends() -> dict[str, object]:
    from minimappr.classifiers.birdnet import BirdNETClassifier
    from minimappr.classifiers.yamnet import YAMNetClassifier

    # Floors at 0 so every clip yields a top-1 label and scores to compare.
    return {"birdnet": BirdNETClassifier(min_confidence=0.0), "yamnet": YAMNetClassifier(min_confidence=0.0)}


def classify(backend, samples: np.ndarray, sample_rate_hz: int) -> tuple[str | None, float, dict[str, float]]:
    result = backend.classify(samples.astype(np.float32), sample_rate_hz)
    return result.label, float(result.confidence), dict(result.scores)


def measure(backends: dict[str, object], clips) -> dict:
    rows = []
    for name, samples, sample_rate_hz in clips:
        for backend_name, backend in backends.items():
            reference_label = None
            for level_db in LEVELS_DB_BELOW_PEAK_NORMALISED:
                scaled = (samples * 10.0 ** (level_db / 20.0)).astype(np.float32)
                f32_label, f32_confidence, f32_scores = classify(backend, scaled, sample_rate_hz)
                pcm_label, pcm_confidence, pcm_scores = classify(backend, legacy_pcm16_round_trip(scaled), sample_rate_hz)
                if reference_label is None:
                    reference_label = f32_label
                rows.append(
                    {
                        "clip": name,
                        "backend": backend_name,
                        "level_db": level_db,
                        "f32_label": f32_label,
                        "pcm16_label": pcm_label,
                        "f32_confidence": f32_confidence,
                        "pcm16_confidence": pcm_confidence,
                        "f32_top1_score_delta": f32_scores.get(f32_label, f32_confidence)
                        - pcm_scores.get(f32_label, 0.0),
                        "reference_label": reference_label,
                        "reference_score_delta": f32_scores.get(reference_label, 0.0)
                        - pcm_scores.get(reference_label, 0.0),
                    }
                )
    return {"rows": rows, "summary": summarise(rows)}


def summarise(rows: list[dict]) -> dict:
    summary: dict[str, dict] = {}
    for backend_name in sorted({row["backend"] for row in rows}):
        per_level = {}
        for level_db in LEVELS_DB_BELOW_PEAK_NORMALISED:
            subset = [row for row in rows if row["backend"] == backend_name and row["level_db"] == level_db]
            reference_deltas = np.array([row["reference_score_delta"] for row in subset])
            top1_deltas = np.array([row["f32_top1_score_delta"] for row in subset])
            per_level[str(level_db)] = {
                "clips": len(subset),
                "top1_agreement": float(np.mean([row["f32_label"] == row["pcm16_label"] for row in subset])),
                "mean_abs_top1_score_delta": float(np.mean(np.abs(top1_deltas))),
                "max_abs_top1_score_delta": float(np.max(np.abs(top1_deltas))),
                "mean_reference_score_delta": float(np.mean(reference_deltas)),
                "f32_reference_score_not_worse_fraction": float(np.mean(reference_deltas >= -1e-6)),
            }
        summary[backend_name] = per_level
    return summary


def wire_cost() -> dict:
    sample_count = int(RENDER_SECONDS_FOR_WIRE_COST * RENDER_SAMPLE_RATE_HZ)
    samples = (0.1 * np.random.default_rng(0).standard_normal(sample_count)).astype(np.float32)
    cost = {}
    for encoding in (PcmSampleEncoding.PCM16LE, PcmSampleEncoding.F32LE):
        raw = encode_pcm_samples(samples, encoding)
        encoded = base64.b64encode(raw).decode()
        started = time.perf_counter()
        for _ in range(10):
            decode_pcm_samples(base64.b64decode(encoded), encoding)
        cost[encoding.value] = {
            "base64_bytes_per_30s_render": len(encoded),
            "python_b64_decode_ms": (time.perf_counter() - started) * 100.0,
        }
    return cost


def verdict(summary: dict) -> dict:
    loud = str(LEVELS_DB_BELOW_PEAK_NORMALISED[0])
    checks = {}
    for backend_name, per_level in summary.items():
        checks[f"{backend_name}_loud_top1_agreement"] = per_level[loud]["top1_agreement"] >= MIN_TOP1_AGREEMENT
        checks[f"{backend_name}_reference_score_not_worse"] = all(
            level["mean_reference_score_delta"] >= -MAX_MEAN_REFERENCE_SCORE_LOSS for level in per_level.values()
        )
    return {"checks": checks, "passed": all(checks.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--dataset-files-per-class",
        type=int,
        default=None,
        help="supplementary run: this many coyote/drone/ambient files each (default: the gate set)",
    )
    arguments = parser.parse_args()
    backends = build_backends()
    per_class = (
        DATASET_FILES_PER_CLASS
        if arguments.dataset_files_per_class is None
        else {class_name: arguments.dataset_files_per_class for class_name in DATASET_FILES_PER_CLASS}
    )
    clips = gate_clips(per_class)
    result = measure(backends, clips)
    result["wire_cost"] = wire_cost()
    result["verdict"] = verdict(result["summary"])
    print(json.dumps({key: result[key] for key in ("summary", "wire_cost", "verdict")}, indent=1))
    if arguments.json:
        arguments.json.parent.mkdir(parents=True, exist_ok=True)
        arguments.json.write_text(json.dumps(result, indent=1))
    for backend in backends.values():
        close = getattr(backend, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    main()
