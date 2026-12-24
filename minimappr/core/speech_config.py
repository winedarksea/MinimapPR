"""Speech contract (C3): settings keys, vocabularies and the frozen sub-config.

``stt_enabled`` (an existing key, now default False) gates the whole speech
pipeline: a continuous per-node VAD scanner would otherwise transcribe
passers-by on outdoor sites. Speech audio is not kept by default (text only).

Capture policy: zone membership is judged on the attributed track position
when the utterance has one, else on the reporting node's position. With
``deny_listed_zones`` an utterance in any deny zone is dropped before STT (no
STT call, no row, no file); with ``allow_listed_zones_only`` only utterances
inside an allow zone are captured. ``speech_capture_unzoned_action`` decides
utterances that fall in no zone at all. A possible talker whose range was not measured
is also skipped when the sector it could be in (``speech_capture_bearing_*``) touches
a deny zone, or is not entirely inside the allow zones in allow-list mode.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from minimappr.core.setting_spec import SettingSpec, parse_comma_separated_names

SPEECH_CAPTURE_POLICY_DENY_LISTED_ZONES = "deny_listed_zones"
SPEECH_CAPTURE_POLICY_ALLOW_LISTED_ZONES_ONLY = "allow_listed_zones_only"
SPEECH_CAPTURE_POLICIES = frozenset({SPEECH_CAPTURE_POLICY_DENY_LISTED_ZONES, SPEECH_CAPTURE_POLICY_ALLOW_LISTED_ZONES_ONLY})
SPEECH_UNZONED_ACTION_CAPTURE = "capture"
SPEECH_UNZONED_ACTION_SKIP = "skip"
SPEECH_UNZONED_ACTIONS = frozenset({SPEECH_UNZONED_ACTION_CAPTURE, SPEECH_UNZONED_ACTION_SKIP})
# Extraction methods (S3 seam, S5 beam extractors). Values match
# ``speech_contracts.SpeechExtractionMethod``.
SPEECH_EXTRACTION_METHODS = frozenset({"clearest_channel", "delay_and_sum_beam", "lcmv_beam"})
# STT engines (S2 registers implementations under these names).
STT_ENGINES = frozenset({"moonshine"})

DEFAULT_SPEECH_VAD_SCANNER_ENABLED = True
DEFAULT_SPEECH_VAD_MODEL_PATH = Path("data/models/silero_vad.onnx")
DEFAULT_SPEECH_VAD_POLL_INTERVAL_SECONDS = 0.5
DEFAULT_SPEECH_VAD_THRESHOLD = 0.5
DEFAULT_SPEECH_VAD_MIN_UTTERANCE_MS = 250.0
DEFAULT_SPEECH_VAD_MAX_UTTERANCE_MS = 20_000.0
DEFAULT_SPEECH_VAD_PRE_ROLL_MS = 300.0
DEFAULT_SPEECH_VAD_POST_ROLL_MS = 300.0
DEFAULT_SPEECH_AUDIO_RETENTION_ENABLED = False
DEFAULT_SPEECH_AUDIO_RETENTION_SECONDS = 86_400.0
DEFAULT_SPEECH_CAPTURE_POLICY = SPEECH_CAPTURE_POLICY_DENY_LISTED_ZONES
DEFAULT_SPEECH_CAPTURE_DENY_ZONE_IDS = ""
DEFAULT_SPEECH_CAPTURE_ALLOW_ZONE_IDS = ""
DEFAULT_SPEECH_CAPTURE_UNZONED_ACTION = SPEECH_UNZONED_ACTION_CAPTURE
DEFAULT_SPEECH_CAPTURE_BEARING_RANGE_M = 10.0
DEFAULT_SPEECH_CAPTURE_BEARING_HALF_ANGLE_DEG = 20.0
# Localization and its label run behind the speech scanner by about a second.
DEFAULT_SPEECH_CAPTURE_DIRECTION_SETTLE_SECONDS = 2.0
MAX_DIRECTION_SETTLE_SECONDS = 10.0
# Beyond this the sector's zone coordinates lose their stated accuracy
# (``speech_bearing_zone_evidence.ZONE_COORDINATE_ERROR_M``).
MAX_BEARING_RANGE_M = 100.0
MIN_BEARING_HALF_ANGLE_DEG = 1.0
# A 90 degree cone around any bearing contains the vertical: the sector is a full circle.
MAX_BEARING_HALF_ANGLE_DEG = 90.0
DEFAULT_SPEECH_EXTRACTION_METHOD = "clearest_channel"
DEFAULT_STT_ENGINE = "moonshine"
DEFAULT_STT_LANGUAGE = "en"
DEFAULT_SPEECH_ATTRIBUTION_MIN_OVERLAP_FRACTION = 0.5
DEFAULT_SPEECH_CONVERSATION_GAP_SECONDS = 10.0

SPEECH_SETTING_SPECS: tuple[SettingSpec, ...] = (
    SettingSpec(
        "speech_vad_scanner_enabled", bool, DEFAULT_SPEECH_VAD_SCANNER_ENABLED, False,
        "Continuous per-node VAD scanner (active only with stt_enabled; restart required).",
    ),
    SettingSpec("speech_vad_model_path", Path, DEFAULT_SPEECH_VAD_MODEL_PATH, False, "Silero VAD ONNX model."),
    SettingSpec(
        "speech_vad_poll_interval_seconds", float, DEFAULT_SPEECH_VAD_POLL_INTERVAL_SECONDS, False,
        "How often the scanner reads new audio from the live buffer (its own task, off the ingest path).",
    ),
    SettingSpec("speech_vad_threshold", float, DEFAULT_SPEECH_VAD_THRESHOLD, True, "VAD speech probability threshold."),
    SettingSpec(
        "speech_vad_min_utterance_ms", float, DEFAULT_SPEECH_VAD_MIN_UTTERANCE_MS, True,
        "Shorter voiced runs are discarded.",
    ),
    SettingSpec(
        "speech_vad_max_utterance_ms", float, DEFAULT_SPEECH_VAD_MAX_UTTERANCE_MS, True,
        "Longer utterances are cut here (must fit the sensor ring buffer with the rolls).",
    ),
    SettingSpec("speech_vad_pre_roll_ms", float, DEFAULT_SPEECH_VAD_PRE_ROLL_MS, True, "Audio kept before VAD onset."),
    SettingSpec("speech_vad_post_roll_ms", float, DEFAULT_SPEECH_VAD_POST_ROLL_MS, True, "Audio kept after VAD offset."),
    SettingSpec(
        "speech_audio_retention_enabled", bool, DEFAULT_SPEECH_AUDIO_RETENTION_ENABLED, True,
        "Keep utterance audio files; off = text only (housekeeping also clears any stored audio).",
    ),
    SettingSpec(
        "speech_audio_retention_seconds", float, DEFAULT_SPEECH_AUDIO_RETENTION_SECONDS, True,
        "With retention on, audio older than this is deleted (the transcript text stays).",
    ),
    SettingSpec(
        "speech_capture_policy", str, DEFAULT_SPEECH_CAPTURE_POLICY, True,
        "deny_listed_zones | allow_listed_zones_only.",
    ),
    SettingSpec(
        "speech_capture_deny_zone_ids", str, DEFAULT_SPEECH_CAPTURE_DENY_ZONE_IDS, True,
        "Comma list of zone ids where speech is never captured.",
    ),
    SettingSpec(
        "speech_capture_allow_zone_ids", str, DEFAULT_SPEECH_CAPTURE_ALLOW_ZONE_IDS, True,
        "Comma list of zone ids captured under allow_listed_zones_only.",
    ),
    SettingSpec(
        "speech_capture_unzoned_action", str, DEFAULT_SPEECH_CAPTURE_UNZONED_ACTION, True,
        "capture | skip for utterances located in no zone.",
    ),
    SettingSpec(
        "speech_capture_bearing_range_m", float, DEFAULT_SPEECH_CAPTURE_BEARING_RANGE_M, True,
        "How far along its bearing a talker without a known position may be (zone lists).",
    ),
    SettingSpec(
        "speech_capture_bearing_half_angle_deg", float, DEFAULT_SPEECH_CAPTURE_BEARING_HALF_ANGLE_DEG, True,
        "How far either side of its bearing such a talker may be; 90 = every direction.",
    ),
    SettingSpec(
        "speech_capture_direction_settle_seconds", float, DEFAULT_SPEECH_CAPTURE_DIRECTION_SETTLE_SECONDS, True,
        "With zone rules: wait this long after an utterance for solves that say where it came from.",
    ),
    SettingSpec(
        "speech_extraction_method", str, DEFAULT_SPEECH_EXTRACTION_METHOD, True,
        "clearest_channel | delay_and_sum_beam | lcmv_beam (beams need a track or bearing).",
    ),
    SettingSpec("stt_engine", str, DEFAULT_STT_ENGINE, False, "Speech-to-text engine (restart required)."),
    SettingSpec("stt_language", str, DEFAULT_STT_LANGUAGE, True, "BCP-47 language hint passed to the engine."),
    SettingSpec(
        "speech_attribution_min_overlap_fraction", float, DEFAULT_SPEECH_ATTRIBUTION_MIN_OVERLAP_FRACTION, True,
        "Minimum share of the utterance a track must be active for to be attributed (track_position tier).",
    ),
    SettingSpec(
        "speech_conversation_gap_seconds", float, DEFAULT_SPEECH_CONVERSATION_GAP_SECONDS, True,
        "Utterances in one zone separated by less than this share a conversation_id.",
    ),
)

SPEECH_SETTING_KEYS: tuple[str, ...] = tuple(spec.key for spec in SPEECH_SETTING_SPECS)


@dataclass(frozen=True, slots=True)
class SpeechVadConfig:
    scanner_enabled: bool
    model_path: Path
    poll_interval_seconds: float
    threshold: float
    min_utterance_ms: float
    max_utterance_ms: float
    pre_roll_ms: float
    post_roll_ms: float


@dataclass(frozen=True, slots=True)
class SpeechCapturePolicyConfig:
    policy: str
    deny_zone_ids: frozenset[str]
    allow_zone_ids: frozenset[str]
    unzoned_action: str
    bearing_range_m: float = DEFAULT_SPEECH_CAPTURE_BEARING_RANGE_M
    bearing_half_angle_deg: float = DEFAULT_SPEECH_CAPTURE_BEARING_HALF_ANGLE_DEG
    direction_settle_seconds: float = DEFAULT_SPEECH_CAPTURE_DIRECTION_SETTLE_SECONDS

    @property
    def zones_restrict_capture(self) -> bool:
        """Whether it matters where a talker without a known position could be."""
        return bool(self.deny_zone_ids) or self.policy == SPEECH_CAPTURE_POLICY_ALLOW_LISTED_ZONES_ONLY

    @property
    def depends_on_position(self) -> bool:
        """Whether a talker's position can change the decision at all."""
        return self.zones_restrict_capture or self.unzoned_action == SPEECH_UNZONED_ACTION_SKIP


@dataclass(frozen=True, slots=True)
class SpeechConfig:
    enabled: bool
    vad: SpeechVadConfig
    audio_retention_enabled: bool
    audio_retention_seconds: float
    audio_dir: Path
    capture_policy: SpeechCapturePolicyConfig
    extraction_method: str
    stt_engine: str
    stt_language: str
    stt_model_id: str
    stt_model_cache_dir: Path
    attribution_min_overlap_fraction: float
    conversation_gap_seconds: float
    transcript_retention_seconds: float


def speech_config_from_settings(settings) -> SpeechConfig:
    return SpeechConfig(
        enabled=bool(settings.stt_enabled),
        vad=SpeechVadConfig(
            scanner_enabled=bool(settings.speech_vad_scanner_enabled),
            model_path=Path(settings.speech_vad_model_path),
            poll_interval_seconds=float(settings.speech_vad_poll_interval_seconds),
            threshold=float(settings.speech_vad_threshold),
            min_utterance_ms=float(settings.speech_vad_min_utterance_ms),
            max_utterance_ms=float(settings.speech_vad_max_utterance_ms),
            pre_roll_ms=float(settings.speech_vad_pre_roll_ms),
            post_roll_ms=float(settings.speech_vad_post_roll_ms),
        ),
        audio_retention_enabled=bool(settings.speech_audio_retention_enabled),
        audio_retention_seconds=float(settings.speech_audio_retention_seconds),
        audio_dir=Path(settings.speech_audio_dir),
        capture_policy=SpeechCapturePolicyConfig(
            policy=str(settings.speech_capture_policy).strip().lower(),
            deny_zone_ids=frozenset(parse_comma_separated_names(settings.speech_capture_deny_zone_ids, lowercase=False)),
            allow_zone_ids=frozenset(
                parse_comma_separated_names(settings.speech_capture_allow_zone_ids, lowercase=False)
            ),
            unzoned_action=str(settings.speech_capture_unzoned_action).strip().lower(),
            bearing_range_m=float(settings.speech_capture_bearing_range_m),
            bearing_half_angle_deg=float(settings.speech_capture_bearing_half_angle_deg),
            direction_settle_seconds=float(settings.speech_capture_direction_settle_seconds),
        ),
        extraction_method=str(settings.speech_extraction_method).strip().lower(),
        stt_engine=str(settings.stt_engine).strip().lower(),
        stt_language=str(settings.stt_language).strip(),
        stt_model_id=str(settings.stt_model_id),
        stt_model_cache_dir=Path(settings.stt_model_cache_dir),
        attribution_min_overlap_fraction=float(settings.speech_attribution_min_overlap_fraction),
        conversation_gap_seconds=float(settings.speech_conversation_gap_seconds),
        transcript_retention_seconds=float(settings.transcript_retention_seconds),
    )


def _vocabulary_error(key: str, value: object, allowed: frozenset[str]) -> str | None:
    if str(value).strip().lower() in allowed:
        return None
    return f"{key}: must be one of {sorted(allowed)}"


def speech_setting_errors(values) -> list[str]:
    """Errors for the C3 keys on *values* (Settings or a merged PATCH view)."""
    errors: list[str] = []
    for key in (
        "speech_vad_poll_interval_seconds",
        "speech_vad_min_utterance_ms",
        "speech_vad_max_utterance_ms",
        "speech_audio_retention_seconds",
        "speech_conversation_gap_seconds",
    ):
        value = getattr(values, key)
        if not (math.isfinite(value) and value > 0.0):
            errors.append(f"{key}: must be finite and > 0")
    for key in ("speech_vad_pre_roll_ms", "speech_vad_post_roll_ms"):
        value = getattr(values, key)
        if not (math.isfinite(value) and value >= 0.0):
            errors.append(f"{key}: must be finite and >= 0")
    for key in ("speech_vad_threshold", "speech_attribution_min_overlap_fraction"):
        if not 0.0 < getattr(values, key) <= 1.0:
            errors.append(f"{key}: must be in (0, 1]")
    if not 0.0 < getattr(values, "speech_capture_bearing_range_m") <= MAX_BEARING_RANGE_M:
        errors.append(f"speech_capture_bearing_range_m: must be in (0, {MAX_BEARING_RANGE_M:g}]")
    half_angle_deg = getattr(values, "speech_capture_bearing_half_angle_deg")
    if not MIN_BEARING_HALF_ANGLE_DEG <= half_angle_deg <= MAX_BEARING_HALF_ANGLE_DEG:
        errors.append(
            "speech_capture_bearing_half_angle_deg: must be in "
            f"[{MIN_BEARING_HALF_ANGLE_DEG:g}, {MAX_BEARING_HALF_ANGLE_DEG:g}]"
        )
    if not 0.0 <= getattr(values, "speech_capture_direction_settle_seconds") <= MAX_DIRECTION_SETTLE_SECONDS:
        errors.append(f"speech_capture_direction_settle_seconds: must be in [0, {MAX_DIRECTION_SETTLE_SECONDS:g}]")
    if getattr(values, "speech_vad_max_utterance_ms") < getattr(values, "speech_vad_min_utterance_ms"):
        errors.append("speech_vad_max_utterance_ms: must be >= speech_vad_min_utterance_ms")
    for key, allowed in (
        ("speech_capture_policy", SPEECH_CAPTURE_POLICIES),
        ("speech_capture_unzoned_action", SPEECH_UNZONED_ACTIONS),
        ("speech_extraction_method", SPEECH_EXTRACTION_METHODS),
        ("stt_engine", STT_ENGINES),
    ):
        error = _vocabulary_error(key, getattr(values, key), allowed)
        if error is not None:
            errors.append(error)
    if not str(getattr(values, "stt_language")).strip():
        errors.append("stt_language: must be non-empty")
    return errors
