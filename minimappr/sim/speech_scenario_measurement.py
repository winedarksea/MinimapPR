"""S6 orchestration: scene x VAD gain condition x attribution mode x extraction method -> report.

``measure_speech_scene`` runs the VAD stage once per gain condition and then every requested
(attribution mode, extraction method) chain pass over the same utterances, scoring coverage,
attribution, WER and confidence. ``format_speech_report_table`` renders the result.

A steered method with ``node_only`` attribution has no direction to steer at: the pipeline
counts ``extraction_failures_SpeechExtractionDirectionUnavailableError`` and makes no row; the
report lists that pass as ``not_applicable`` instead of scoring empty output.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from minimappr.config import Settings
from minimappr.core.speech_contracts import SpeechExtractionMethod, SpeechToTextEngine
from minimappr.sim.speech_scenario_chain import (
    ATTRIBUTION_MODE_NODE_ONLY,
    ATTRIBUTION_MODES,
    EXTRACTION_METHODS,
    chain_run_summary_counters,
    release_scene_pins,
    run_chain_over_utterances,
)
from minimappr.sim.speech_scenario_metrics import (
    SpeechScenarioScoringConfig,
    score_attribution,
    score_transcripts,
    score_vad_coverage,
    word_error_rate,
)
from minimappr.sim.speech_scenario_scenes import REPO_ROOT, RenderedSpeechScene, played_dry_clip
from minimappr.sim.speech_scenario_vad_stage import (
    InputGainSpeechProbabilityModel,
    SpeechScenarioVadStageConfig,
    run_vad_scanner_over_scene,
)

REPORT_SCHEMA_VERSION = 1
# Git-ignored (``data/*``); bundles are keyed by scenario/clip/binary hash, so stale ones are never reused.
DEFAULT_SPEECH_SCENE_CACHE_DIRECTORY = REPO_ROOT / "data" / "sim_cache" / "speech_scenes"
MOONSHINE_SNAPSHOT_DIRECTORY = "models--onnx-community--moonshine-base-ONNX"
STEERED_EXTRACTION_METHODS = frozenset(
    {SpeechExtractionMethod.DELAY_AND_SUM_BEAM.value, SpeechExtractionMethod.LCMV_BEAM.value}
)


# Simulated tetra full scale is 120 dB SPL (MEMS acoustic overload), so ~60 dB SPL speech at the
# node lands near -60 dBFS; +30 dB puts it near -30 dBFS, the level Silero was trained on.
PROPOSED_VAD_INPUT_GAIN_DB = 30.0
SHIPPED_VAD_INPUT_GAIN_DB = 0.0


@dataclass(frozen=True, slots=True)
class SpeechScenarioMeasurementConfig:
    """``vad_input_gain_conditions_db``: 0 dB = production chain as shipped; the others run the
    scanner through ``InputGainSpeechProbabilityModel`` (what an S1 input gain would buy)."""

    vad_input_gain_conditions_db: tuple[float, ...] = (SHIPPED_VAD_INPUT_GAIN_DB, PROPOSED_VAD_INPUT_GAIN_DB)
    attribution_modes: tuple[str, ...] = ATTRIBUTION_MODES
    extraction_methods: tuple[str, ...] = EXTRACTION_METHODS
    vad_stage: SpeechScenarioVadStageConfig = SpeechScenarioVadStageConfig()
    scoring: SpeechScenarioScoringConfig = SpeechScenarioScoringConfig()


def gain_condition_key(gain_db: float) -> str:
    return f"vad_gain_{gain_db:+.0f}db"


def find_moonshine_cache_directory(candidates: Sequence[Path]) -> Path | None:
    for candidate in candidates:
        if (Path(candidate) / MOONSHINE_SNAPSHOT_DIRECTORY).is_dir():
            return Path(candidate)
    return None


def build_local_moonshine_engine(model_cache_directory: Path) -> SpeechToTextEngine:
    """Moonshine from a local snapshot only (never downloads); loads eagerly so a broken cache fails here."""
    from minimappr.classifiers.speech_to_text_engines import SpeechToTextEngineBuildRequest, build_speech_to_text_engine

    settings = Settings()
    engine = build_speech_to_text_engine(
        SpeechToTextEngineBuildRequest(
            engine_key="moonshine", model_id=settings.stt_model_id, model_cache_dir=model_cache_directory, local_files_only=True
        )
    )
    engine.load()
    return engine


def dry_clip_stt_reference(scene: RenderedSpeechScene, stt_engine: SpeechToTextEngine, *, score_wer: bool) -> dict:
    """STT on each talker's dry clip as played: the ceiling the room chain is compared with."""
    language = Settings().speech_config().stt_language
    reference = {}
    for talker in scene.talkers:
        samples, sample_rate_hz = played_dry_clip(talker)
        result = stt_engine.transcribe(samples, sample_rate_hz, language=language)
        entry: dict = {"confidence": result.confidence, "hypothesis": result.text}
        if score_wer:
            wer = word_error_rate(talker.reference_transcript or "", result.text, allow_reference_prefix=talker.reference_truncated_by_scene)
            entry.update(wer=wer.rate, reference_words_used=wer.reference_words_used, reference_words_total=wer.reference_words_total)
        reference[talker.source_id] = entry
    return reference


async def measure_speech_scene(
    scene: RenderedSpeechScene,
    *,
    vad_model: Any,
    stt_engine: SpeechToTextEngine,
    score_wer: bool,
    config: SpeechScenarioMeasurementConfig = SpeechScenarioMeasurementConfig(),
) -> dict:
    vad_config = Settings(stt_enabled=True).speech_config().vad
    conditions = {}
    for gain_db in config.vad_input_gain_conditions_db:
        model = vad_model if gain_db == SHIPPED_VAD_INPUT_GAIN_DB else InputGainSpeechProbabilityModel(vad_model, gain_db)
        started = time.perf_counter()
        vad_stage = await run_vad_scanner_over_scene(scene, vad_model=model, vad_config=vad_config, config=config.vad_stage)
        condition: dict = {
            "vad_input_gain_db": gain_db,
            "vad": score_vad_coverage(scene, vad_stage),
            "vad_wall_seconds": round(time.perf_counter() - started, 3),
            "vad_scanner": {
                "node_counters": vad_stage.scanner_status.get("nodes", {}).get(scene.node_id, {}),
                "segmenter": vad_stage.scanner_status.get("segmenter", {}),
                "tick_errors": vad_stage.scanner_status.get("tick_errors"),
            },
            "passes": {},
        }
        try:
            for mode in config.attribution_modes:
                for method in config.extraction_methods:
                    key = f"{mode}/{method}"
                    if mode == ATTRIBUTION_MODE_NODE_ONLY and method in STEERED_EXTRACTION_METHODS:
                        run = await run_chain_over_utterances(scene, vad_stage, attribution_mode=mode, extraction_method=method, stt_engine=stt_engine)
                        condition["passes"][key] = {"not_applicable": True, "rows": len(run.records), "counters": chain_run_summary_counters(run)}
                        continue
                    started = time.perf_counter()
                    run = await run_chain_over_utterances(scene, vad_stage, attribution_mode=mode, extraction_method=method, stt_engine=stt_engine)
                    condition["passes"][key] = {
                        "attribution_mode": mode,
                        "extraction_method": method,
                        "attribution": score_attribution(scene, vad_stage, run, config.scoring),
                        "transcripts": score_transcripts(scene, vad_stage, run, score_wer=score_wer),
                        "counters": chain_run_summary_counters(run),
                        "wall_seconds": round(time.perf_counter() - started, 3),
                    }
        finally:
            release_scene_pins(vad_stage)
        conditions[gain_condition_key(gain_db)] = condition
    return {
        "scene_id": scene.scene_id,
        "duration_s": round(scene.duration_s, 3),
        "talkers": [talker.source_id for talker in scene.talkers],
        "sources": [{"source_id": source.source_id, "label_category": source.label_category} for source in scene.sources],
        "dry_clip_stt": dry_clip_stt_reference(scene, stt_engine, score_wer=score_wer),
        "conditions": conditions,
    }


def _fmt(value: Any, pattern: str = "{:.2f}") -> str:
    return "-" if value is None else pattern.format(value)


def format_speech_report_table(report: dict) -> str:
    """One coverage line per scene x condition, then one row per chain pass."""
    lines = []
    header = (
        f"{'scene':<22} {'vad gain':>8} {'pass':<34} {'rows':>4} {'attribution tiers':<28} {'attr acc':>8} "
        f"{'prim acc':>8} {'non-talk':>8} {'conf':>5}  WER per talker"
    )
    for scene in report["scenes"]:
        for condition in scene["conditions"].values():
            vad = condition["vad"]
            by_talker = " ".join(f"{talker}={value:.1%}" for talker, value in vad["coverage_by_talker"].items())
            lines.append(
                f"{scene['scene_id']} @ VAD gain {condition['vad_input_gain_db']:+.0f} dB: coverage {vad['coverage']:.1%} "
                f"(with rolls {vad['coverage_with_rolls']:.1%}; {by_talker}); {len(vad['utterances'])} utterances, "
                f"{vad['emitted_seconds_outside_talker_windows']:.2f} s outside talker windows"
            )
        dry = " ".join(f"{talker}={_fmt(values.get('wer'))}" for talker, values in scene["dry_clip_stt"].items())
        lines.append(f"{scene['scene_id']}: dry-clip STT WER (ceiling) {dry}")
        lines.append(header)
        for condition in scene["conditions"].values():
            for key, entry in condition["passes"].items():
                prefix = f"{scene['scene_id']:<22} {condition['vad_input_gain_db']:>+7.0f}  {key:<34}"
                if entry.get("not_applicable"):
                    lines.append(f"{prefix} {'n/a (node_only has no direction to steer at)'}")
                    continue
                attribution, transcripts = entry["attribution"], entry["transcripts"]
                tiers = ",".join(f"{tier}:{count}" for tier, count in sorted(attribution["tier_counts"].items()))
                wers = " ".join(
                    f"{talker}={_fmt(values.get('wer'))}" for talker, values in transcripts["talkers"].items()
                )
                if transcripts["row_to_talker_assignment"] != "attributed_track":
                    wers += " (oracle talker assignment)"
                lines.append(
                    f"{prefix} {attribution['rows']:>4} {tiers:<28} {_fmt(attribution['attribution_accuracy']):>8} "
                    f"{_fmt(attribution['primary_attribution_accuracy']):>8} {attribution['attributions_to_non_talker_track']:>8} "
                    f"{_fmt(transcripts['mean_confidence']):>5}  {wers}"
                )
        lines.append("")
    return "\n".join(lines)
