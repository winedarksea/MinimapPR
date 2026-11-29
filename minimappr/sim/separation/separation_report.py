"""Per-scene / per-source separation results and table / JSON output.

``evaluate_source_estimates`` scores a separator's mono estimates against a ``StemBundle``
at one node and reference channel. Undefined metrics (silent stem or estimate) become
NaN with an ``undefined_reason`` label instead of being dropped or clamped.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from minimappr.sim.separation.projection_distortion_metrics import (
    SeparationMetricUndefinedError,
    effective_filter_taps,
)
from minimappr.sim.separation.separation_metrics import (
    SeparationMetricConfig,
    bss_eval_metrics,
    scale_invariant_sdr_db,
)
from minimappr.sim.separation.stem_bundle import StemBundle

FULL_BAND_LABEL = "full"
REPORT_SCHEMA_VERSION = 1
TABLE_DECIMALS = 2
METRIC_COLUMNS = ("si_sdr_db", "sdr_db", "sir_db", "sar_db")


@dataclass(frozen=True)
class SourceSeparationResult:
    """Metrics for one source estimate in one band. NaN metrics carry ``undefined_reason``."""

    scene_id: str
    separator_name: str
    source_id: str
    label: str
    node_id: str
    reference_channel: int
    band_label: str
    si_sdr_db: float
    sdr_db: float
    sir_db: float
    sar_db: float
    distortion_filter_taps: int
    residual_counted_as_interference: bool
    undefined_reason: str | None = None
    silent_interferers_excluded: int = 0


@dataclass
class SceneSeparationReport:
    """All per-source results of one separator on one scene."""

    scene_id: str
    separator_name: str
    results: list[SourceSeparationResult] = field(default_factory=list)

    def results_for_band(self, band_label: str) -> list[SourceSeparationResult]:
        return [result for result in self.results if result.band_label == band_label]

    def median_metric_db(self, metric_name: str, band_label: str = FULL_BAND_LABEL) -> float:
        """Median of one metric over the band's defined results; NaN when none are defined."""
        if metric_name not in METRIC_COLUMNS:
            raise KeyError(f"unknown metric {metric_name!r}; expected one of {METRIC_COLUMNS}")
        values = [getattr(r, metric_name) for r in self.results_for_band(band_label)]
        defined = [v for v in values if not math.isnan(v)]
        return float(np.median(defined)) if defined else math.nan

    def to_json_payload(self) -> dict:
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "scene_id": self.scene_id,
            "separator_name": self.separator_name,
            "results": [_json_safe_row(asdict(result)) for result in self.results],
        }

    @classmethod
    def from_json_payload(cls, payload: dict) -> SceneSeparationReport:
        if int(payload.get("schema_version", 0)) != REPORT_SCHEMA_VERSION:
            raise ValueError(f"unsupported separation report schema_version {payload.get('schema_version')}")
        results = [SourceSeparationResult(**_decode_json_row(row)) for row in payload["results"]]
        return cls(scene_id=payload["scene_id"], separator_name=payload["separator_name"], results=results)

    def write_json(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json_payload(), indent=2, allow_nan=False))
        return path


def _json_safe_row(row: dict) -> dict:
    """Strict JSON has no NaN/inf: encode non-finite metrics as strings."""
    return {
        key: (repr(value) if isinstance(value, float) and not math.isfinite(value) else value)
        for key, value in row.items()
    }


def _decode_json_row(row: dict) -> dict:
    decoded = dict(row)
    for metric_name in METRIC_COLUMNS:
        decoded[metric_name] = float(decoded[metric_name])
    return decoded


def load_scene_report_json(path: Path) -> SceneSeparationReport:
    return SceneSeparationReport.from_json_payload(json.loads(Path(path).read_text()))


def _format_metric(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "+inf" if value > 0 else "-inf"
    return f"{value:.{TABLE_DECIMALS}f}"


def format_markdown_table(reports: list[SceneSeparationReport]) -> str:
    """One Markdown row per source result across every report."""
    header = ["scene", "separator", "source", "label", "node", "ch", "band", *METRIC_COLUMNS, "undefined"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for report in reports:
        for r in report.results:
            cells = [
                r.scene_id, r.separator_name, r.source_id, r.label, r.node_id, str(r.reference_channel),
                r.band_label, *(_format_metric(getattr(r, name)) for name in METRIC_COLUMNS),
                r.undefined_reason or "",
            ]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _undefined_result(base: dict, reason: str) -> SourceSeparationResult:
    return SourceSeparationResult(
        **base, si_sdr_db=math.nan, sdr_db=math.nan, sir_db=math.nan, sar_db=math.nan, undefined_reason=reason
    )


def evaluate_source_estimates(
    stem_bundle: StemBundle,
    node_id: str,
    source_estimates: dict[str, np.ndarray],
    scene_id: str,
    separator_name: str,
    reference_channel: int = 0,
    metric_config: SeparationMetricConfig = SeparationMetricConfig(),
    count_residual_as_interference: bool = True,
) -> SceneSeparationReport:
    """Score mono ``source_estimates[source_id]`` against that source's stem at
    ``reference_channel`` of ``node_id``; every other source's stem (and the residual, when
    ``count_residual_as_interference``) is an interferer reference. With the residual
    excluded, ambient leakage counts as artifact (SAR) instead of interference (SIR)."""
    unknown = set(source_estimates) - set(stem_bundle.node_source_ids(node_id))
    if unknown:
        raise KeyError(f"estimates for sources without stems at {node_id!r}: {sorted(unknown)}")
    channel_stems = {
        source_id: stem_bundle.source_stem(node_id, source_id)[reference_channel]
        for source_id in stem_bundle.node_source_ids(node_id)
    }
    residual = stem_bundle.residual_stem(node_id)
    residual_used = count_residual_as_interference and residual is not None
    band_label = metric_config.band_limit.label if metric_config.band_limit else FULL_BAND_LABEL
    report = SceneSeparationReport(scene_id=scene_id, separator_name=separator_name)
    for source_id, estimate in source_estimates.items():
        interferers = [stem for other_id, stem in channel_stems.items() if other_id != source_id]
        if residual_used:
            interferers.append(residual[reference_channel])
        base = {
            "scene_id": scene_id,
            "separator_name": separator_name,
            "source_id": source_id,
            "label": stem_bundle.source(source_id).label,
            "node_id": node_id,
            "reference_channel": reference_channel,
            "band_label": band_label,
            "distortion_filter_taps": effective_filter_taps(metric_config.distortion_filter_length_taps),
            "residual_counted_as_interference": residual_used,
        }
        target = channel_stems[source_id]
        try:
            si_sdr = scale_invariant_sdr_db(estimate, target, metric_config, stem_bundle.sample_rate_hz)
            bss = bss_eval_metrics(estimate, target, interferers, metric_config, stem_bundle.sample_rate_hz)
        except SeparationMetricUndefinedError as undefined:
            report.results.append(_undefined_result(base, undefined.reason))
            continue
        report.results.append(
            SourceSeparationResult(
                **base, si_sdr_db=si_sdr, sdr_db=bss.sdr_db, sir_db=bss.sir_db, sar_db=bss.sar_db,
                silent_interferers_excluded=len(bss.silent_interferer_indices),
            )
        )
    return report
