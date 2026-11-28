"""Drone-head precision/recall on short continuous-source clips vs the survey (plan 3E).

A continuous-source clip is ~2 s (policy ``classifier_clip_seconds``): 4
YAMNet frames. This benchmark builds labelled clips from the local
``drone_dataset/wav`` (drone clips are 0.5 s each, so a drone clip
cycles several with equal-power crossfades, as the flyby gate does) and
scores the real ``DroneHeadClassifier`` decision on real YAMNet embeddings
under two rules: the plain frame-fraction vote (``min_winning_frame_count``
1) and the shipped short-clip rule (``DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT``).

Clip sets: clean drone and ambient at the short length; drone mixed into
ambient at several SNRs (faint, partly masked passes); and the survey length
(30 s) for pure drone, pure ambient and a short drone pass inside ambient.

The drone head was trained on this dataset, so every number is optimistic;
ambient false positives are the figure to watch. Run
``python -m minimappr.sim.drone_head_short_clip_benchmark`` for the table;
``tests/test_drone_head_short_clip_benchmark.py`` runs a small sample.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile
from scipy.signal import resample_poly

from minimappr.classifiers.routing_continuous_clip_context import DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT
from minimappr.core.detector_family_config import DetectorFamily, builtin_detector_family_policy
from minimappr.sim.drone_flyby_audio_assets import crossfade_cycle
from minimappr.sim.drone_flyby_gate_config import drone_dataset_directory

YAMNET_SAMPLE_RATE_HZ = 16_000
SURVEY_CLIP_SECONDS = 30.0
DRONE_LABEL = "drone"
FRACTION_ONLY_MIN_WINNING_FRAME_COUNT = 1


@dataclass(frozen=True)
class ShortClipBenchmarkConfig:
    short_clip_seconds: float = field(
        default_factory=lambda: float(
            builtin_detector_family_policy(DetectorFamily.CONTINUOUS_SOURCE).classifier_clip_seconds
        )
    )
    short_clip_count: int = 300
    survey_clip_count: int = 40
    mixed_snrs_db: tuple[float, ...] = (0.0, -6.0, -12.0)
    survey_drone_pass_seconds: float = 6.0
    survey_drone_pass_snr_db: float = 0.0
    # Equal-power join between cycled 0.5 s drone clips (as the flyby gate).
    crossfade_seconds: float = 0.01
    # Near-silent dataset clips carry no class evidence.
    minimum_clip_rms: float = 1.0e-4
    drone_level_rms: float = 0.05
    seed: int = 20261128


@dataclass(frozen=True)
class ClipSetScore:
    name: str
    is_drone: bool
    clip_count: int
    frame_count: int
    drone_rate_by_rule: dict[str, float]
    other_positive_rate_by_rule: dict[str, float]


def _read_mono(path: Path) -> np.ndarray:
    samples, rate_hz = soundfile.read(str(path), dtype="float64", always_2d=True)
    mono = samples.mean(axis=1)
    if rate_hz != YAMNET_SAMPLE_RATE_HZ:
        ratio = Fraction(YAMNET_SAMPLE_RATE_HZ, int(rate_hz))
        mono = resample_poly(mono, ratio.numerator, ratio.denominator)
    return mono


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0


class DatasetClipSource:
    """Seeded short and long clips from ``drone_dataset/wav/{drone,ambient}``."""

    def __init__(self, dataset_directory: Path, config: ShortClipBenchmarkConfig) -> None:
        self._config = config
        self._rng = np.random.default_rng(config.seed)
        self._drone_paths = sorted((dataset_directory / "drone").glob("*.wav"))
        self._ambient_paths = sorted((dataset_directory / "ambient").glob("*.wav"))
        if not self._drone_paths or not self._ambient_paths:
            raise FileNotFoundError(f"{dataset_directory} lacks drone/ or ambient/ WAVs")

    def _usable(self, paths: list[Path]) -> np.ndarray:
        while True:
            samples = _read_mono(paths[int(self._rng.integers(len(paths)))])
            if _rms(samples) >= self._config.minimum_clip_rms:
                return samples

    def drone(self, seconds: float) -> np.ndarray:
        total_samples = int(round(seconds * YAMNET_SAMPLE_RATE_HZ))
        crossfade_samples = int(round(self._config.crossfade_seconds * YAMNET_SAMPLE_RATE_HZ))
        clips: list[np.ndarray] = []
        while sum(clip.size for clip in clips) < total_samples + crossfade_samples * len(clips):
            clip = self._usable(self._drone_paths)
            clips.append(clip / _rms(clip))
        stream = crossfade_cycle(clips, total_samples, crossfade_samples)
        return stream * self._config.drone_level_rms

    def ambient(self, seconds: float) -> np.ndarray:
        total_samples = int(round(seconds * YAMNET_SAMPLE_RATE_HZ))
        pieces: list[np.ndarray] = []
        while sum(piece.size for piece in pieces) < total_samples:
            samples = self._usable(self._ambient_paths)
            if not pieces and samples.size > total_samples:
                offset = int(self._rng.integers(0, samples.size - total_samples + 1))
                return samples[offset : offset + total_samples]
            pieces.append(samples)
        return np.concatenate(pieces)[:total_samples]

    @staticmethod
    def mixed(drone: np.ndarray, ambient: np.ndarray, snr_db: float) -> np.ndarray:
        return ambient + drone * (_rms(ambient) / max(_rms(drone), 1.0e-12)) * 10.0 ** (snr_db / 20.0)

    def survey_with_drone_pass(self) -> np.ndarray:
        config = self._config
        survey = self.ambient(SURVEY_CLIP_SECONDS).copy()
        drone = self.drone(config.survey_drone_pass_seconds)
        start = int(self._rng.integers(0, survey.size - drone.size + 1))
        survey[start : start + drone.size] = self.mixed(
            drone, survey[start : start + drone.size], config.survey_drone_pass_snr_db
        )
        return survey


def clip_set_builders(source: DatasetClipSource, config: ShortClipBenchmarkConfig) -> list[tuple[str, bool, int, Callable[[], np.ndarray]]]:
    """(name, is_drone, count, build) for every clip set."""
    short_seconds = config.short_clip_seconds
    builders: list[tuple[str, bool, int, Callable[[], np.ndarray]]] = [
        ("drone_short", True, config.short_clip_count, lambda: source.drone(short_seconds)),
        ("ambient_short", False, config.short_clip_count, lambda: source.ambient(short_seconds)),
    ]
    for snr_db in config.mixed_snrs_db:
        builders.append(
            (
                f"drone_in_ambient_short_snr{snr_db:+.0f}db",
                True,
                config.short_clip_count,
                lambda snr_db=snr_db: source.mixed(source.drone(short_seconds), source.ambient(short_seconds), snr_db),
            )
        )
    builders += [
        ("drone_survey", True, config.survey_clip_count, lambda: source.drone(SURVEY_CLIP_SECONDS)),
        ("ambient_survey", False, config.survey_clip_count, lambda: source.ambient(SURVEY_CLIP_SECONDS)),
        (
            f"survey_with_{config.survey_drone_pass_seconds:.0f}s_drone_pass",
            True,
            config.survey_clip_count,
            source.survey_with_drone_pass,
        ),
    ]
    return builders


def score_clip_sets(
    embed: Callable[[np.ndarray], np.ndarray],
    heads_by_rule: dict[str, object],
    builders: list[tuple[str, bool, int, Callable[[], np.ndarray]]],
) -> list[ClipSetScore]:
    """``embed`` maps audio to YAMNet ``[frames, 1024]``; each head's
    ``classify_embedding`` labels the frames under its rule."""
    scores: list[ClipSetScore] = []
    for name, is_drone, count, build in builders:
        drone_hits = {rule: 0 for rule in heads_by_rule}
        other_hits = {rule: 0 for rule in heads_by_rule}
        frame_count = 0
        for _ in range(count):
            frames = embed(build().astype(np.float32))
            frame_count = int(frames.shape[0])
            for rule, head in heads_by_rule.items():
                label = head.classify_embedding(frames).label
                drone_hits[rule] += int(label == DRONE_LABEL)
                other_hits[rule] += int(label not in (DRONE_LABEL, "unknown"))
        scores.append(
            ClipSetScore(
                name=name,
                is_drone=is_drone,
                clip_count=count,
                frame_count=frame_count,
                drone_rate_by_rule={rule: hits / count for rule, hits in drone_hits.items()},
                other_positive_rate_by_rule={rule: hits / count for rule, hits in other_hits.items()},
            )
        )
    return scores


def build_real_embedder_and_heads(settings) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, object]]:
    """Production YAMNet member and drone heads differing only in the short-clip rule."""
    import dataclasses  # noqa: PLC0415

    from minimappr.classifiers.factory import _build_backend  # noqa: PLC0415
    from minimappr.classifiers.routing import load_routing  # noqa: PLC0415

    routing = load_routing(settings)
    yamnet = _build_backend(routing.classifiers["yamnet"], settings, needs_embeddings=True)
    drone_head_spec = routing.classifiers["drone_head"]
    heads = {
        f"fraction_only(k={FRACTION_ONLY_MIN_WINNING_FRAME_COUNT})": _build_backend(
            dataclasses.replace(drone_head_spec, min_winning_frame_count=FRACTION_ONLY_MIN_WINNING_FRAME_COUNT),
            settings,
        ),
        f"short_clip_rule(k={DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT})": _build_backend(
            dataclasses.replace(drone_head_spec, min_winning_frame_count=DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT),
            settings,
        ),
    }
    if yamnet is None or any(head is None for head in heads.values()):
        raise RuntimeError("YAMNet or the drone head model is unavailable")

    def embed(samples: np.ndarray) -> np.ndarray:
        result = yamnet.classify(samples, YAMNET_SAMPLE_RATE_HZ)
        return np.asarray(result.features["embedding_frames"], dtype=np.float32)

    return embed, heads


def format_score_table(scores: list[ClipSetScore]) -> str:
    rules = list(scores[0].drone_rate_by_rule)
    header = f"{'clip set':40} {'n':>5} {'frames':>6} " + " ".join(f"{rule:>30}" for rule in rules)
    lines = [header, "(drone sets: recall; ambient sets: false-positive rate; 'other' = coyote etc.)"]
    for score in scores:
        cells = " ".join(
            f"{'drone=' + format(score.drone_rate_by_rule[rule], '.3f') + ' other=' + format(score.other_positive_rate_by_rule[rule], '.3f'):>30}"
            for rule in rules
        )
        lines.append(f"{score.name:40} {score.clip_count:>5} {score.frame_count:>6} {cells}")
    return "\n".join(lines)


def main() -> None:
    from minimappr.config import Settings  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--short-clip-count", type=int, default=ShortClipBenchmarkConfig.short_clip_count)
    parser.add_argument("--survey-clip-count", type=int, default=ShortClipBenchmarkConfig.survey_clip_count)
    arguments = parser.parse_args()
    config = ShortClipBenchmarkConfig(
        short_clip_count=arguments.short_clip_count, survey_clip_count=arguments.survey_clip_count
    )
    embed, heads = build_real_embedder_and_heads(Settings.from_env())
    source = DatasetClipSource(drone_dataset_directory(), config)
    print(format_score_table(score_clip_sets(embed, heads, clip_set_builders(source, config))))
    print(f"short clip = {config.short_clip_seconds:g} s; survey = {SURVEY_CLIP_SECONDS:g} s")


if __name__ == "__main__":
    main()
