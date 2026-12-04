"""Same-label retrieval quality of stored YAMNet clip embeddings.

Compares the "find similar" variants on real audio, through the production
YAMNet member (``_build_backend(..., needs_embeddings=True)``) and the uint8
storage codec, so the numbers match what the API ranks:

  mean          plain cosine over the mean-pooled clip embedding (shipped baseline)
  mean+centre   cosine after subtracting a reference mean embedding
  energy        frame pooling weighted by frame RMS (silence can't dominate faint clips)
  energy+centre both

The reference mean comes from a drone_dataset sample *disjoint* from the
evaluated clips, as a shipped resource would.

Metric: precision@k for same-label neighbours. "cross-source" excludes the
query's own recording from the candidates (segments of one recording are
trivially similar) and only scores labels with >= 2 recordings. Each noise
condition adds the field ambience bed at the given SNR to *every* clip.

Usage:
  python scripts/evaluate_embedding_retrieval.py [--drone-clips-per-label 80] [--seed 0]
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from minimappr.classifiers.embedding_codec import decode_compact_embedding, encode_compact_embedding  # noqa: E402
from minimappr.classifiers.yamnet import YAMNET_FRAME_HOP_SECONDS, YAMNET_FRAME_WINDOW_SECONDS  # noqa: E402
from minimappr.utils.audio import read_wav_mono  # noqa: E402

YAMNET_SAMPLE_RATE_HZ = 16_000
SEGMENT_SECONDS = 2.0
MIN_SEGMENT_SECONDS = 1.0
SNR_CONDITIONS_DB: tuple[float | None, ...] = (None, 20.0, 6.0)
PRECISION_AT_K = (1, 5)
FIELD_AUDIO_DIR = REPO_ROOT / "tests" / "fixtures" / "field_audio"
BIRD_BUNDLE_DIR = Path.home() / ".cache" / "minimappr" / "field_fixtures" / "bluefin_bird_snippets_v1" / "bluefin_bird_snippets_v1"
DRONE_DATASET_DIR = REPO_ROOT / "drone_dataset" / "wav"
DRONE_DATASET_LABELS = ("drone", "ambient")
EVAL_PREP_VERSION = "eval"
_EPSILON = 1e-12


@dataclass(frozen=True)
class LabelledClip:
    label: str
    source_id: str
    samples_16k: np.ndarray


def _to_16k(samples: np.ndarray, sample_rate_hz: int) -> np.ndarray:
    if sample_rate_hz == YAMNET_SAMPLE_RATE_HZ:
        return samples.astype(np.float32)
    divisor = np.gcd(int(sample_rate_hz), YAMNET_SAMPLE_RATE_HZ)
    return resample_poly(samples, YAMNET_SAMPLE_RATE_HZ // divisor, int(sample_rate_hz) // divisor).astype(np.float32)


def _segments(label: str, source_id: str, samples_16k: np.ndarray) -> list[LabelledClip]:
    segment_samples = int(SEGMENT_SECONDS * YAMNET_SAMPLE_RATE_HZ)
    clips = []
    for start in range(0, samples_16k.size, segment_samples):
        segment = samples_16k[start : start + segment_samples]
        if segment.size >= MIN_SEGMENT_SECONDS * YAMNET_SAMPLE_RATE_HZ:
            clips.append(LabelledClip(label, source_id, segment))
    return clips


def load_bird_clips() -> list[LabelledClip]:
    clips: list[LabelledClip] = []
    manifest = tomllib.loads((FIELD_AUDIO_DIR / "manifest.toml").read_text(encoding="utf-8"))
    for entry in manifest["clip"]:
        if entry["role"] != "bird":
            continue
        samples, rate = read_wav_mono(FIELD_AUDIO_DIR / entry["file"])
        clips += _segments(entry["species"].strip().lower(), f"xc:{entry['file']}", _to_16k(samples, rate))
    snippets_csv = BIRD_BUNDLE_DIR / "snippets.csv"
    if snippets_csv.exists():
        with snippets_csv.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["role"] != "bird":
                    continue
                samples, rate = read_wav_mono(BIRD_BUNDLE_DIR / row["file"])
                clips += _segments(row["label"].strip().lower(), f"bluefin:{row['file']}", _to_16k(samples, rate))
    else:
        print(f"note: {snippets_csv} missing (python scripts/fetch_field_fixtures.py); field_audio only")
    return clips


def _drone_dataset_paths(rng: random.Random, per_label: int, skip: int) -> dict[str, list[Path]]:
    selected = {}
    for label in DRONE_DATASET_LABELS:
        paths = sorted((DRONE_DATASET_DIR / label).rglob("*.wav"))
        rng.shuffle(paths)
        selected[label] = paths[skip : skip + per_label]
    return selected


def load_drone_clips(paths_by_label: dict[str, list[Path]]) -> list[LabelledClip]:
    clips = []
    for label, paths in paths_by_label.items():
        for path in paths:
            samples, rate = read_wav_mono(path)
            clips.append(LabelledClip(label, f"drone_dataset:{path.name}", _to_16k(samples, rate)))
    return clips


def load_ambience_bed() -> np.ndarray:
    samples, rate = read_wav_mono(FIELD_AUDIO_DIR / "ambience_forest_breeze_xc980972.wav")
    return _to_16k(samples, rate)


def add_ambience(samples: np.ndarray, bed: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    offset = int(rng.integers(0, max(1, bed.size - samples.size)))
    noise = np.resize(bed[offset:], samples.size)
    signal_rms = float(np.sqrt(np.mean(samples**2))) + _EPSILON
    noise_rms = float(np.sqrt(np.mean(noise**2))) + _EPSILON
    return (samples + noise * (signal_rms / noise_rms) * 10 ** (-snr_db / 20.0)).astype(np.float32)


def frame_rms_weights(samples_16k: np.ndarray, frame_count: int) -> np.ndarray:
    """RMS of the audio under each YAMNet frame's 0.96 s patch."""
    hop = int(YAMNET_FRAME_HOP_SECONDS * YAMNET_SAMPLE_RATE_HZ)
    window = int(YAMNET_FRAME_WINDOW_SECONDS * YAMNET_SAMPLE_RATE_HZ)
    weights = np.empty(frame_count, dtype=np.float64)
    for index in range(frame_count):
        patch = samples_16k[index * hop : index * hop + window]
        weights[index] = float(np.sqrt(np.mean(patch**2))) if patch.size else 0.0
    total = float(weights.sum())
    return weights / total if total > _EPSILON else np.full(frame_count, 1.0 / frame_count)


def build_embedder():
    from minimappr.classifiers.factory import _build_backend  # noqa: PLC0415
    from minimappr.classifiers.routing import load_routing  # noqa: PLC0415
    from minimappr.config import Settings  # noqa: PLC0415

    settings = Settings()
    yamnet = _build_backend(load_routing(settings).classifiers["yamnet"], settings, needs_embeddings=True)
    if yamnet is None:
        raise RuntimeError("YAMNet backend unavailable")

    def embed_frames(samples_16k: np.ndarray) -> np.ndarray:
        result = yamnet.classify(samples_16k, YAMNET_SAMPLE_RATE_HZ)
        return np.asarray(result.features["embedding_frames"], dtype=np.float32)

    return embed_frames


def _stored(vector: np.ndarray) -> np.ndarray:
    """Round-trip through the uint8 codec, as the similarity table holds it."""
    return decode_compact_embedding(encode_compact_embedding(vector, "yamnet/1", EVAL_PREP_VERSION))


def pooled_embeddings(embed_frames, clips: list[LabelledClip]) -> dict[str, np.ndarray]:
    mean_rows, energy_rows = [], []
    for clip in clips:
        frames = embed_frames(clip.samples_16k)
        mean_rows.append(_stored(frames.mean(axis=0)))
        weights = frame_rms_weights(clip.samples_16k, frames.shape[0])
        energy_rows.append(_stored((frames * weights[:, None]).sum(axis=0)))
    return {"mean": np.stack(mean_rows), "energy": np.stack(energy_rows)}


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, _EPSILON)


def precision_at_k(vectors: np.ndarray, clips: list[LabelledClip], *, cross_source: bool) -> dict[int, float]:
    unit = _unit_rows(vectors)
    similarity = unit @ unit.T
    labels = np.array([clip.label for clip in clips])
    sources = np.array([clip.source_id for clip in clips])
    sources_per_label = {label: set(sources[labels == label]) for label in set(labels)}
    hits = {k: [] for k in PRECISION_AT_K}
    for query in range(len(clips)):
        candidates = np.ones(len(clips), dtype=bool)
        candidates[query] = False
        if cross_source:
            if len(sources_per_label[labels[query]]) < 2:
                continue
            candidates &= sources != sources[query]
        candidate_indices = np.flatnonzero(candidates)
        ranked = candidate_indices[np.argsort(-similarity[query, candidate_indices], kind="stable")]
        for k in PRECISION_AT_K:
            top = ranked[:k]
            if top.size:
                hits[k].append(float(np.mean(labels[top] == labels[query])))
    return {k: (float(np.mean(values)) if values else float("nan")) for k, values in hits.items()}


def evaluate(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    eval_paths = _drone_dataset_paths(rng, args.drone_clips_per_label, skip=0)
    reference_paths = _drone_dataset_paths(random.Random(args.seed), args.reference_clips_per_label, skip=args.drone_clips_per_label)
    embed_frames = build_embedder()

    reference_clips = load_drone_clips(reference_paths)
    reference_pooled = pooled_embeddings(embed_frames, reference_clips)
    reference_means = {name: matrix.mean(axis=0) for name, matrix in reference_pooled.items()}

    corpora = {"birds": load_bird_clips(), "drone_vs_ambient": load_drone_clips(eval_paths)}
    bed = load_ambience_bed()
    noise_rng = np.random.default_rng(args.seed)

    print(f"reference mean from {len(reference_clips)} disjoint drone_dataset clips")
    header = f"{'corpus':18} {'snr':>6} {'variant':14} " + " ".join(
        f"{f'P@{k}':>7} {f'xP@{k}':>7}" for k in PRECISION_AT_K
    )
    print(header)
    for corpus_name, clips in corpora.items():
        print(f"# {corpus_name}: {len(clips)} clips, {len({c.label for c in clips})} labels, "
              f"{len({c.source_id for c in clips})} recordings")
        for snr_db in SNR_CONDITIONS_DB:
            conditioned = clips if snr_db is None else [
                LabelledClip(c.label, c.source_id, add_ambience(c.samples_16k, bed, snr_db, noise_rng)) for c in clips
            ]
            pooled = pooled_embeddings(embed_frames, conditioned)
            variants = {
                "mean": pooled["mean"],
                "mean+centre": pooled["mean"] - reference_means["mean"],
                "energy": pooled["energy"],
                "energy+centre": pooled["energy"] - reference_means["energy"],
            }
            for variant_name, vectors in variants.items():
                same = precision_at_k(vectors, conditioned, cross_source=False)
                cross = precision_at_k(vectors, conditioned, cross_source=True)
                cells = " ".join(f"{same[k]:7.3f} {cross[k]:7.3f}" for k in PRECISION_AT_K)
                snr_text = "clean" if snr_db is None else f"{snr_db:.0f}dB"
                print(f"{corpus_name:18} {snr_text:>6} {variant_name:14} {cells}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drone-clips-per-label", type=int, default=80)
    parser.add_argument("--reference-clips-per-label", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
