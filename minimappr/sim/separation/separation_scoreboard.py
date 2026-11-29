"""Separation scoreboard: render catalog scenes, run registered separators, score, compare.

``run_separation_scoreboard`` renders each scene with ``minimappr-sim --stems`` (cached), runs every
requested separator on the node's recorded mixture, and scores SI-SDR / SDR / SIR / SAR per scored
source in every configured band with ``separation_report.evaluate_source_estimates``. Each row
also carries the scene's *input SIR* (the scorer's SIR of the unprocessed stem mixture, same band),
so ``sir_improvement_db`` is 0 for a pass-through (see ``stem_mixture_sir_db``).

``compare_scoreboard_to_baseline`` is the ratchet: gated scenes may not regress beyond the
per-metric tolerance against the committed baseline JSON.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from minimappr.sim.separation.oracle_reference_separators import (
    SeparatorUnavailableError,
    resolve_separator,
)
from minimappr.sim.separation.separation_gate_config import (
    DEFAULT_RENDER_CACHE_DIRECTORY,
    RatchetTolerances,
    SceneConditionPins,
    ScoreboardEvaluationConfig,
)
from minimappr.sim.separation.separation_metrics import BandLimitConfig
from minimappr.sim.separation.separation_report import (
    FULL_BAND_LABEL,
    METRIC_COLUMNS,
    SceneSeparationReport,
    SourceSeparationResult,
    evaluate_source_estimates,
)
from minimappr.sim.separation.separation_scene_catalog import SceneGating, SeparationSceneSpec
from minimappr.sim.separation.separation_scene_conditions import TargetSceneConditions, measure_scene_conditions
from minimappr.sim.separation.separation_scene_rendering import (
    RenderedSeparationScene,
    load_rendered_scene,
    render_scene_bundle,
    resolve_sim_binary,
)

SCOREBOARD_SCHEMA_VERSION = 1
TABLE_DECIMALS = 2
RowKey = tuple[str, str, str, str]  # (scene_id, separator_name, source_id, band_label)
STEM_MIXTURE_PSEUDO_SEPARATOR = "stem_mixture_input"


def band_label(band: BandLimitConfig | None) -> str:
    return band.label if band is not None else FULL_BAND_LABEL


def stem_mixture_sir_db(
    rendered: RenderedSeparationScene, evaluation: ScoreboardEvaluationConfig, band: BandLimitConfig | None
) -> dict[str, float]:
    """Input SIR per scored source: the same BSS-Eval SIR, measured on the pre-limiter stem sum at
    the reference channel. Using the scorer itself (not a plain energy ratio) makes "doing
    nothing" exactly 0 dB of improvement even when two sources are correlated (same song type);
    a pass-through deviating from it exposes limiter, quantisation or channel-order errors."""
    truth = rendered.ground_truth
    stem_mixture = truth.stem_bundle.mixture_from_stems(truth.node_id)[truth.reference_channel]
    report = evaluate_source_estimates(
        truth.stem_bundle, truth.node_id, {source_id: stem_mixture for source_id in truth.scored_source_ids},
        rendered.scene.scene_id, STEM_MIXTURE_PSEUDO_SEPARATOR, reference_channel=truth.reference_channel,
        metric_config=evaluation.metric_config.with_band(band),
        count_residual_as_interference=evaluation.count_background_noise_as_interference,
    )
    return {result.source_id: result.sir_db for result in report.results}


def _json_float(value: float) -> float | str:
    return value if math.isfinite(value) else repr(value)


@dataclass
class SeparationScoreboard:
    """Every scored row plus the context needed to read it (gating, input SIR, scene conditions)."""

    reports: list[SceneSeparationReport] = field(default_factory=list)
    input_sir_by_scene_source_band: dict[tuple[str, str, str], float] = field(default_factory=dict)
    scene_gating: dict[str, str] = field(default_factory=dict)
    scene_conditions: list[TargetSceneConditions] = field(default_factory=list)
    unavailable_separators: dict[str, str] = field(default_factory=dict)
    elapsed_seconds: float = 0.0

    def results_by_key(self) -> dict[RowKey, SourceSeparationResult]:
        return {
            (r.scene_id, r.separator_name, r.source_id, r.band_label): r
            for report in self.reports
            for r in report.results
        }

    def sir_improvement_db(self, result: SourceSeparationResult) -> float:
        return result.sir_db - self.input_sir_by_scene_source_band[(result.scene_id, result.source_id, result.band_label)]

    def separator_names(self) -> set[str]:
        return {report.separator_name for report in self.reports}

    def to_json_payload(self) -> dict:
        return {
            "schema_version": SCOREBOARD_SCHEMA_VERSION,
            "scene_gating": dict(self.scene_gating),
            "input_sir_db": [
                {"scene_id": scene_id, "source_id": source_id, "band_label": band, "input_sir_db": _json_float(value)}
                for (scene_id, source_id, band), value in self.input_sir_by_scene_source_band.items()
            ],
            "scene_conditions": [
                {key: _json_float(value) if isinstance(value, float) else value for key, value in c.to_json_payload().items()}
                for c in self.scene_conditions
            ],
            "unavailable_separators": dict(self.unavailable_separators),
            "reports": [report.to_json_payload() for report in self.reports],
        }

    @classmethod
    def from_json_payload(cls, payload: dict) -> SeparationScoreboard:
        if int(payload.get("schema_version", 0)) != SCOREBOARD_SCHEMA_VERSION:
            raise ValueError(f"unsupported scoreboard schema_version {payload.get('schema_version')}")
        return cls(
            reports=[SceneSeparationReport.from_json_payload(report) for report in payload["reports"]],
            input_sir_by_scene_source_band={
                (row["scene_id"], row["source_id"], row["band_label"]): float(row["input_sir_db"])
                for row in payload["input_sir_db"]
            },
            scene_gating=dict(payload["scene_gating"]),
            scene_conditions=[
                TargetSceneConditions(**{k: float(v) if k not in ("scene_id", "source_id") else v for k, v in row.items()})
                for row in payload.get("scene_conditions", [])
            ],
            unavailable_separators=dict(payload.get("unavailable_separators", {})),
        )

    def write_json(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json_payload(), indent=1, allow_nan=False) + "\n")
        return path


def load_scoreboard_json(path: Path) -> SeparationScoreboard:
    return SeparationScoreboard.from_json_payload(json.loads(Path(path).read_text()))


def _format_db(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "+inf" if value > 0 else "-inf"
    return f"{value:.{TABLE_DECIMALS}f}"


def format_scoreboard_table(scoreboard: SeparationScoreboard) -> str:
    """Markdown table, one row per (scene, separator, source, band)."""
    header = ["scene", "gating", "separator", "source", "band", "SI-SDR", "SDR", "SIR", "SAR", "dSIR", "undefined"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for report in scoreboard.reports:
        for r in report.results:
            cells = [
                r.scene_id, scoreboard.scene_gating.get(r.scene_id, "?"), r.separator_name, r.source_id, r.band_label,
                *(_format_db(getattr(r, name)) for name in METRIC_COLUMNS),
                _format_db(scoreboard.sir_improvement_db(r)), r.undefined_reason or "",
            ]
            lines.append("| " + " | ".join(cells) + " |")
    for name, reason in scoreboard.unavailable_separators.items():
        lines.append(f"\nunavailable separator {name}: {reason}")
    return "\n".join(lines)


def _validated_estimates(estimates: dict[str, np.ndarray], rendered: RenderedSeparationScene, separator_name: str) -> dict[str, np.ndarray]:
    frame_count = rendered.mixture.shape[-1]
    expected = set(rendered.scene.scored_source_ids)
    if set(estimates) != expected:
        raise ValueError(f"{separator_name} on {rendered.scene.scene_id}: estimates for {sorted(estimates)}, expected {sorted(expected)}")
    validated = {}
    for source_id, estimate in estimates.items():
        estimate = np.asarray(estimate, dtype=np.float64)
        if estimate.shape != (frame_count,):
            raise ValueError(f"{separator_name}/{source_id}: estimate shape {estimate.shape} != ({frame_count},)")
        validated[source_id] = estimate
    return validated


def run_separation_scoreboard(
    scenes: list[SeparationSceneSpec],
    separator_names: list[str],
    evaluation: ScoreboardEvaluationConfig = ScoreboardEvaluationConfig(),
    scene_pins: SceneConditionPins = SceneConditionPins(),
    cache_directory: Path = DEFAULT_RENDER_CACHE_DIRECTORY,
    sim_binary: Path | None = None,
) -> SeparationScoreboard:
    """Render (cached), separate and score every scene x separator x band."""
    started = time.perf_counter()
    sim_binary = sim_binary or resolve_sim_binary()
    scoreboard = SeparationScoreboard()
    separators = {}
    for name in separator_names:
        try:
            separators[name] = resolve_separator(name)
        except SeparatorUnavailableError as unavailable:
            scoreboard.unavailable_separators[name] = str(unavailable)
    for scene in scenes:
        bundle_path = render_scene_bundle(scene, cache_directory, sim_binary, evaluation.render_timeout_seconds)
        rendered = load_rendered_scene(bundle_path, scene, evaluation.reference_channel)
        scoreboard.scene_gating[scene.scene_id] = scene.gating.value
        scoreboard.scene_conditions.extend(
            measure_scene_conditions(scene, rendered.stem_bundle, evaluation.reference_channel, scene_pins)
        )
        for band in evaluation.metric_bands:
            for source_id, sir_db in stem_mixture_sir_db(rendered, evaluation, band).items():
                scoreboard.input_sir_by_scene_source_band[(scene.scene_id, source_id, band_label(band))] = sir_db
        for name, separator in separators.items():
            estimates = _validated_estimates(separator(rendered.mixture, rendered.ground_truth), rendered, name)
            for band in evaluation.metric_bands:
                scoreboard.reports.append(
                    evaluate_source_estimates(
                        rendered.stem_bundle, scene.node_id, estimates, scene.scene_id, name,
                        reference_channel=evaluation.reference_channel,
                        metric_config=evaluation.metric_config.with_band(band),
                        count_residual_as_interference=evaluation.count_background_noise_as_interference,
                    )
                )
    scoreboard.elapsed_seconds = time.perf_counter() - started
    return scoreboard


@dataclass(frozen=True)
class RatchetFinding:
    row_key: RowKey
    metric_name: str
    baseline_db: float
    current_db: float

    @property
    def change_db(self) -> float:
        return self.current_db - self.baseline_db

    def describe(self) -> str:
        return f"{'/'.join(self.row_key)} {self.metric_name}: baseline {_format_db(self.baseline_db)} -> {_format_db(self.current_db)}"


@dataclass
class RatchetComparison:
    regressions: list[RatchetFinding] = field(default_factory=list)
    improvements: list[RatchetFinding] = field(default_factory=list)
    missing_rows: list[RowKey] = field(default_factory=list)
    rows_not_in_baseline: list[RowKey] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.regressions and not self.missing_rows


def _regressed(baseline: float, current: float, tolerance: float) -> bool:
    if math.isnan(baseline):
        return False
    if math.isnan(current):
        return True
    if math.isinf(baseline) and baseline > 0:
        return current != baseline
    return current < baseline - tolerance


def compare_scoreboard_to_baseline(
    current: SeparationScoreboard, baseline: SeparationScoreboard, tolerances: RatchetTolerances = RatchetTolerances()
) -> RatchetComparison:
    """Gated scenes only, and only separators/scenes the current run covered."""
    comparison = RatchetComparison()
    gated = {scene_id for scene_id, gating in current.scene_gating.items() if gating == SceneGating.GATED.value}
    current_rows = current.results_by_key()
    run_separators = current.separator_names()
    for key, baseline_row in baseline.results_by_key().items():
        scene_id, separator_name = key[0], key[1]
        if scene_id not in gated or separator_name not in run_separators:
            continue
        current_row = current_rows.get(key)
        if current_row is None:
            comparison.missing_rows.append(key)
            continue
        for metric_name, tolerance in tolerances.allowed_regression_db.items():
            finding = RatchetFinding(key, metric_name, getattr(baseline_row, metric_name), getattr(current_row, metric_name))
            if _regressed(finding.baseline_db, finding.current_db, tolerance):
                comparison.regressions.append(finding)
            elif math.isfinite(finding.change_db) and finding.change_db > tolerances.improvement_report_threshold_db:
                comparison.improvements.append(finding)
    baseline_keys = set(baseline.results_by_key())
    comparison.rows_not_in_baseline = [key for key in current_rows if key not in baseline_keys and key[0] in gated]
    return comparison
