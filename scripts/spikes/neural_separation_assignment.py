"""Output-to-source assignment and the go/no-go verdict for the M10 neural separation spike.

Every assignment here is an ORACLE: it reads the ground-truth stems to decide which network output
belongs to which source. A deployed system would need a blind assignment (bearing, classifier,
activity overlap), so the neural numbers are an upper bound on what the models could deliver.

- ``hungarian_assignment``: one output per scored source, maximising total in-band SI-SDR
  (scipy ``linear_sum_assignment``). With fewer outputs than sources (Conv-TasNet's 2 outputs on the
  3-bird scene) every source takes its best output independently and reuse is recorded.
- ``oracle_group_sum_assignment``: each output goes to whichever stem (scored source, unscored
  source or background) it matches best; a scored source's estimate is the sum of its outputs
  (how MixIT over-separation is usually credited). A source that wins no output keeps its
  Hungarian output, and that is recorded.
- ``best_single_output``: for neural-after-beamformer, the output that best matches the source.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from minimappr.sim.separation.separation_metrics import (
    SeparationMetricConfig,
    SeparationMetricUndefinedError,
    scale_invariant_sdr_db,
)

UNDEFINED_SCORE_DB = -math.inf


@dataclass(frozen=True)
class GoCriterion:
    """Plan criterion: >= 3 dB median gain over the beamformer on two thirds of scenes, no scene
    more than 1 dB worse, and ONNX export (with ONNX Runtime reproducing the model) works.
    Per-scene gain = median over scored sources of (neural - LCMV) in-band SI-SDR."""

    required_median_gain_db: float = 3.0
    required_scene_fraction: float = 2.0 / 3.0
    worst_allowed_scene_loss_db: float = -1.0


def _si_sdr_or_floor(estimate: np.ndarray, reference: np.ndarray, metric: SeparationMetricConfig, rate_hz: int) -> float:
    try:
        return scale_invariant_sdr_db(estimate, reference, metric, rate_hz)
    except SeparationMetricUndefinedError:
        return UNDEFINED_SCORE_DB


def si_sdr_matrix(outputs: np.ndarray, references: list[np.ndarray], metric: SeparationMetricConfig, rate_hz: int) -> np.ndarray:
    """(n_outputs, n_references) in-band SI-SDR."""
    return np.array([[_si_sdr_or_floor(output, reference, metric, rate_hz) for reference in references] for output in outputs])


@dataclass
class AssignmentOutcome:
    estimates: dict[str, np.ndarray]
    chosen_outputs: dict[str, list[int]]
    notes: list[str] = field(default_factory=list)


def hungarian_assignment(
    outputs: np.ndarray, source_ids: tuple[str, ...], stems: dict[str, np.ndarray], metric: SeparationMetricConfig, rate_hz: int
) -> AssignmentOutcome:
    scores = si_sdr_matrix(outputs, [stems[source_id] for source_id in source_ids], metric, rate_hz)
    finite_scores = np.where(np.isfinite(scores), scores, np.nanmin(scores[np.isfinite(scores)]) - 100.0)
    outcome = AssignmentOutcome({}, {})
    if outputs.shape[0] >= len(source_ids):
        output_rows, source_columns = linear_sum_assignment(finite_scores, maximize=True)
        for row, column in zip(output_rows, source_columns):
            outcome.estimates[source_ids[column]] = outputs[row].astype(np.float64)
            outcome.chosen_outputs[source_ids[column]] = [int(row)]
        return outcome
    for column, source_id in enumerate(source_ids):
        row = int(np.argmax(finite_scores[:, column]))
        outcome.estimates[source_id] = outputs[row].astype(np.float64)
        outcome.chosen_outputs[source_id] = [row]
    outcome.notes.append(f"{outputs.shape[0]} outputs < {len(source_ids)} sources: per-source argmax, outputs reused")
    return outcome


def oracle_group_sum_assignment(
    outputs: np.ndarray, source_ids: tuple[str, ...], all_stems: dict[str, np.ndarray], metric: SeparationMetricConfig, rate_hz: int
) -> AssignmentOutcome:
    """``all_stems`` = every stem at the reference channel (scored + unscored sources + background)."""
    stem_names = list(all_stems)
    scores = si_sdr_matrix(outputs, [all_stems[name] for name in stem_names], metric, rate_hz)
    winners = [stem_names[int(np.argmax(row))] for row in scores]
    hungarian = hungarian_assignment(outputs, source_ids, all_stems, metric, rate_hz)
    outcome = AssignmentOutcome({}, {})
    for source_id in source_ids:
        rows = [index for index, winner in enumerate(winners) if winner == source_id]
        if not rows:
            outcome.estimates[source_id] = hungarian.estimates[source_id]
            outcome.chosen_outputs[source_id] = hungarian.chosen_outputs[source_id]
            outcome.notes.append(f"{source_id}: won no output; kept its Hungarian output")
            continue
        outcome.estimates[source_id] = np.sum(outputs[rows].astype(np.float64), axis=0)
        outcome.chosen_outputs[source_id] = rows
    return outcome


def best_single_output(outputs: np.ndarray, reference: np.ndarray, metric: SeparationMetricConfig, rate_hz: int) -> tuple[np.ndarray, int]:
    scores = si_sdr_matrix(outputs, [reference], metric, rate_hz)[:, 0]
    index = int(np.argmax(scores))
    return outputs[index].astype(np.float64), index


@dataclass(frozen=True)
class SceneGain:
    scene_id: str
    median_gain_db: float
    per_source_gain_db: dict[str, float]


@dataclass(frozen=True)
class GoVerdict:
    separator_name: str
    scene_gains: tuple[SceneGain, ...]
    onnx_export_ok: bool
    criterion: GoCriterion

    @property
    def scenes_meeting_gain(self) -> int:
        return sum(gain.median_gain_db >= self.criterion.required_median_gain_db for gain in self.scene_gains)

    @property
    def worst_scene_gain_db(self) -> float:
        return min(gain.median_gain_db for gain in self.scene_gains)

    @property
    def gain_fraction_ok(self) -> bool:
        return self.scenes_meeting_gain >= math.ceil(self.criterion.required_scene_fraction * len(self.scene_gains) - 1e-9)

    @property
    def no_scene_worse_ok(self) -> bool:
        return self.worst_scene_gain_db >= self.criterion.worst_allowed_scene_loss_db

    @property
    def go(self) -> bool:
        return self.gain_fraction_ok and self.no_scene_worse_ok and self.onnx_export_ok

    def summary(self) -> str:
        return (
            f"{self.separator_name}: {self.scenes_meeting_gain}/{len(self.scene_gains)} scenes >= "
            f"{self.criterion.required_median_gain_db:g} dB, worst scene {self.worst_scene_gain_db:+.2f} dB, "
            f"ONNX {'ok' if self.onnx_export_ok else 'FAILED'} -> {'GO' if self.go else 'NO-GO'}"
        )


def go_verdict(
    separator_name: str,
    neural_si_sdr_db: dict[tuple[str, str], float],
    beamformer_si_sdr_db: dict[tuple[str, str], float],
    scene_ids: list[str],
    onnx_export_ok: bool,
    criterion: GoCriterion = GoCriterion(),
) -> GoVerdict:
    """``*_si_sdr_db`` keyed by (scene_id, source_id), in-band."""
    gains = []
    for scene_id in scene_ids:
        per_source = {
            source_id: neural_si_sdr_db[(scene, source_id)] - beamformer_si_sdr_db[(scene, source_id)]
            for scene, source_id in neural_si_sdr_db
            if scene == scene_id
        }
        gains.append(SceneGain(scene_id, statistics.median(per_source.values()), per_source))
    return GoVerdict(separator_name, tuple(gains), onnx_export_ok, criterion)
