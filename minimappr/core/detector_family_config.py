"""Detector families and their per-family policy (use-case plan 0A).

Mirrors ``minimappr-core/src/detector_families/{mod,policy}.rs``; both read
``tests/fixtures/detector_family_policy_cases.json``, and
``tests/test_detector_family_config.py`` also compares against the Rust
``detector-family-oracle``.

Why families: one class-blind trigger fails each use case differently (a
gunshot needs a tight onset-centred solve and a max-over-frames clip, a faint
howl a solve spanning the call, a drone a fix every cadence). ``broadband`` is
today's trigger and inherits every existing Settings value, so the defaults
behave exactly as before.

Settings: ``localization_detector_family_policies`` is a JSON object keyed by
family, each value a partial override of that family's built-in policy. In a
resolved policy ``None`` means "inherit the global Settings value"
(``localization_window_seconds``, ``trigger_cooldown_seconds``,
``classifier_event_clip_seconds``, ``classifier_event_clip_pre_onset_seconds``,
``classifier_score_pooling``). The enable flag is not part of the JSON: the
per-family Settings booleans are the kill switch, and ``broadband`` is always on.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Mapping

from minimappr.classifiers.score_pooling_mode import ClassifierScorePooling


class DetectorFamily(StrEnum):
    # Today's trigger: absolute RMS gate or noise-floor-relative excess.
    BROADBAND = "broadband"
    # Short transient (gunshot, clap): short-block excess decision.
    IMPULSE = "impulse"
    # Long faint narrowband call (howl): long integration in one band.
    SUSTAINED_NARROWBAND = "sustained_narrowband"
    # A source that keeps sounding (drone): solve every cadence while open.
    CONTINUOUS_SOURCE = "continuous_source"


class SolveSpanPolicy(StrEnum):
    # solve_window_seconds centred as today (event onset or frame centre).
    FIXED_WINDOW = "fixed_window"
    # solve_window_seconds centred tightly on the detected onset.
    ONSET_CENTRED = "onset_centred"
    # From trigger open to close, capped at max_solve_span_seconds.
    TRIGGER_OPEN_TO_CLOSE = "trigger_open_to_close"


class DetectorFamilyPolicyError(ValueError):
    """``localization_detector_family_policies`` does not resolve to valid policies."""


# --- built-in family defaults (plan Waves 1-3; gates may retune them) ---
# Same values and reasons as policy.rs.
_IMPULSE_SOLVE_WINDOW_SECONDS = 0.04
_IMPULSE_COOLDOWN_SECONDS = 0.2
_IMPULSE_CLASSIFIER_CLIP_SECONDS = 1.0
_IMPULSE_CLASSIFIER_CLIP_PRE_ONSET_SECONDS = 0.1
_SUSTAINED_NARROWBAND_MAX_SOLVE_SPAN_SECONDS = 4.0
_SUSTAINED_NARROWBAND_CLASSIFIER_CLIP_SECONDS = 3.0
_SUSTAINED_NARROWBAND_CLASSIFIER_CLIP_PRE_ONSET_SECONDS = 0.5
_CONTINUOUS_SOURCE_SOLVE_WINDOW_SECONDS = 0.25
_CONTINUOUS_SOURCE_CADENCE_SECONDS = 0.5
_CONTINUOUS_SOURCE_CLASSIFIER_CLIP_SECONDS = 2.0
_CONTINUOUS_SOURCE_CLASSIFIER_CLIP_PRE_ONSET_SECONDS = 0.0


@dataclass(frozen=True, slots=True)
class DetectorFamilyPolicy:
    enabled: bool
    solve_span_policy: SolveSpanPolicy
    solve_window_seconds: float | None
    max_solve_span_seconds: float | None
    cooldown_seconds: float | None
    cadence_seconds: float | None
    classifier_clip_seconds: float | None
    classifier_clip_pre_onset_seconds: float | None
    classifier_score_pooling: ClassifierScorePooling | None
    may_start_track: bool

    def effective_solve_window_seconds(self, global_window_seconds: float) -> float:
        return global_window_seconds if self.solve_window_seconds is None else self.solve_window_seconds

    def effective_cooldown_seconds(self, global_cooldown_seconds: float) -> float:
        return global_cooldown_seconds if self.cooldown_seconds is None else self.cooldown_seconds

    def effective_classifier_clip_seconds(self, global_clip_seconds: float) -> float:
        return global_clip_seconds if self.classifier_clip_seconds is None else self.classifier_clip_seconds

    def effective_classifier_clip_pre_onset_seconds(self, global_pre_onset_seconds: float) -> float:
        if self.classifier_clip_pre_onset_seconds is None:
            return global_pre_onset_seconds
        return self.classifier_clip_pre_onset_seconds

    def effective_classifier_score_pooling(self, global_pooling: ClassifierScorePooling) -> ClassifierScorePooling:
        return global_pooling if self.classifier_score_pooling is None else self.classifier_score_pooling

    def to_wire(self) -> dict[str, Any]:
        """The JSON shape the Rust policy serializes to (enum values as strings)."""
        return {
            field.name: (value.value if isinstance(value, StrEnum) else value)
            for field in dataclasses.fields(self)
            for value in (getattr(self, field.name),)
        }


_INHERIT_EVERYTHING = DetectorFamilyPolicy(
    enabled=False,
    solve_span_policy=SolveSpanPolicy.FIXED_WINDOW,
    solve_window_seconds=None,
    max_solve_span_seconds=None,
    cooldown_seconds=None,
    cadence_seconds=None,
    classifier_clip_seconds=None,
    classifier_clip_pre_onset_seconds=None,
    classifier_score_pooling=None,
    may_start_track=True,
)

_BUILTIN_POLICIES: dict[DetectorFamily, DetectorFamilyPolicy] = {
    DetectorFamily.BROADBAND: _INHERIT_EVERYTHING,
    DetectorFamily.IMPULSE: dataclasses.replace(
        _INHERIT_EVERYTHING,
        solve_span_policy=SolveSpanPolicy.ONSET_CENTRED,
        solve_window_seconds=_IMPULSE_SOLVE_WINDOW_SECONDS,
        cooldown_seconds=_IMPULSE_COOLDOWN_SECONDS,
        classifier_clip_seconds=_IMPULSE_CLASSIFIER_CLIP_SECONDS,
        classifier_clip_pre_onset_seconds=_IMPULSE_CLASSIFIER_CLIP_PRE_ONSET_SECONDS,
        classifier_score_pooling=ClassifierScorePooling.MAX_OVER_FRAMES,
    ),
    DetectorFamily.SUSTAINED_NARROWBAND: dataclasses.replace(
        _INHERIT_EVERYTHING,
        solve_span_policy=SolveSpanPolicy.TRIGGER_OPEN_TO_CLOSE,
        max_solve_span_seconds=_SUSTAINED_NARROWBAND_MAX_SOLVE_SPAN_SECONDS,
        classifier_clip_seconds=_SUSTAINED_NARROWBAND_CLASSIFIER_CLIP_SECONDS,
        classifier_clip_pre_onset_seconds=_SUSTAINED_NARROWBAND_CLASSIFIER_CLIP_PRE_ONSET_SECONDS,
        classifier_score_pooling=ClassifierScorePooling.MEAN,
    ),
    DetectorFamily.CONTINUOUS_SOURCE: dataclasses.replace(
        _INHERIT_EVERYTHING,
        solve_window_seconds=_CONTINUOUS_SOURCE_SOLVE_WINDOW_SECONDS,
        cadence_seconds=_CONTINUOUS_SOURCE_CADENCE_SECONDS,
        classifier_clip_seconds=_CONTINUOUS_SOURCE_CLASSIFIER_CLIP_SECONDS,
        classifier_clip_pre_onset_seconds=_CONTINUOUS_SOURCE_CLASSIFIER_CLIP_PRE_ONSET_SECONDS,
        classifier_score_pooling=ClassifierScorePooling.PER_SEGMENT,
        may_start_track=False,
    ),
}

_NULLABLE_SECONDS_FIELDS = (
    "solve_window_seconds",
    "max_solve_span_seconds",
    "cooldown_seconds",
    "cadence_seconds",
    "classifier_clip_seconds",
    "classifier_clip_pre_onset_seconds",
)
_OVERRIDABLE_FIELDS = frozenset(
    {"solve_span_policy", *_NULLABLE_SECONDS_FIELDS, "classifier_score_pooling", "may_start_track"}
)


def builtin_detector_family_policy(family: DetectorFamily) -> DetectorFamilyPolicy:
    return _BUILTIN_POLICIES[family]


@dataclass(frozen=True, slots=True)
class DetectorFamilyEnables:
    """The per-family Settings enable flags (``broadband`` is always on)."""

    impulse: bool = False
    sustained_narrowband: bool = False
    continuous_source: bool = False

    def is_enabled(self, family: DetectorFamily) -> bool:
        if family is DetectorFamily.BROADBAND:
            return True
        return bool(getattr(self, family.value))


@dataclass(frozen=True, slots=True)
class DetectorFamilyPolicySet:
    policies: Mapping[DetectorFamily, DetectorFamilyPolicy]

    def policy(self, family: DetectorFamily) -> DetectorFamilyPolicy:
        return self.policies[family]

    def is_enabled(self, family: DetectorFamily) -> bool:
        return self.policies[family].enabled

    def to_wire(self) -> dict[str, dict[str, Any]]:
        return {family.value: policy.to_wire() for family, policy in self.policies.items()}


def _invalid_type(family_name: str, field_name: str, value: object, expected: str) -> DetectorFamilyPolicyError:
    return DetectorFamilyPolicyError(
        f"{family_name}: invalid type: {type(value).__name__} for {field_name}, expected {expected}"
    )


def _parse_override_field(family_name: str, field_name: str, value: object) -> object:
    """One override value; mirrors the Rust serde rules (``null`` on a
    non-nullable field keeps the built-in, signalled by returning ``_KEEP``)."""
    if field_name in _NULLABLE_SECONDS_FIELDS:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _invalid_type(family_name, field_name, value, "a number or null")
        return float(value)
    if field_name == "classifier_score_pooling":
        if value is None:
            return None
        if not isinstance(value, str):
            raise _invalid_type(family_name, field_name, value, "a string or null")
        try:
            return ClassifierScorePooling(value)
        except ValueError as exc:
            raise DetectorFamilyPolicyError(f"{family_name}: unknown variant {value!r} for {field_name}") from exc
    if value is None:
        return _KEEP
    if field_name == "solve_span_policy":
        if not isinstance(value, str):
            raise _invalid_type(family_name, field_name, value, "a string")
        try:
            return SolveSpanPolicy(value)
        except ValueError as exc:
            raise DetectorFamilyPolicyError(f"{family_name}: unknown variant {value!r} for {field_name}") from exc
    if not isinstance(value, bool):
        raise _invalid_type(family_name, field_name, value, "a boolean")
    return value


_KEEP = object()


def parse_detector_family_policy_overrides(payload: object) -> dict[DetectorFamily, dict[str, object]]:
    """Validated partial overrides, family -> {field: value}."""
    if not isinstance(payload, dict):
        raise DetectorFamilyPolicyError("detector family policies must be a JSON object")
    overrides: dict[DetectorFamily, dict[str, object]] = {}
    for family_name, family_override in payload.items():
        try:
            family = DetectorFamily(family_name)
        except ValueError as exc:
            raise DetectorFamilyPolicyError(f"unknown detector family {family_name!r}") from exc
        if not isinstance(family_override, dict):
            raise _invalid_type(family_name, "the policy", family_override, "a policy object")
        fields: dict[str, object] = {}
        for field_name, value in family_override.items():
            if field_name not in _OVERRIDABLE_FIELDS:
                raise DetectorFamilyPolicyError(
                    f"{family_name}: unknown field {field_name!r}, expected one of {sorted(_OVERRIDABLE_FIELDS)}"
                )
            parsed = _parse_override_field(family_name, field_name, value)
            if parsed is not _KEEP:
                fields[field_name] = parsed
        overrides[family] = fields
    return overrides


def resolve_detector_family_policies(
    payload: object, enables: DetectorFamilyEnables
) -> DetectorFamilyPolicySet:
    """Applies the Settings JSON and enable flags to the built-ins, then validates."""
    overrides = parse_detector_family_policy_overrides(payload)
    policies: dict[DetectorFamily, DetectorFamilyPolicy] = {}
    for family in DetectorFamily:
        policy = dataclasses.replace(
            _BUILTIN_POLICIES[family], **overrides.get(family, {}), enabled=enables.is_enabled(family)
        )
        _validate_detector_family_policy(family, policy)
        policies[family] = policy
    return DetectorFamilyPolicySet(policies=policies)


def default_detector_family_policy_set() -> DetectorFamilyPolicySet:
    """Built-ins with every optional family off: today's behaviour."""
    return resolve_detector_family_policies({}, DetectorFamilyEnables())


def _validate_detector_family_policy(family: DetectorFamily, policy: DetectorFamilyPolicy) -> None:
    name = family.value

    def require(field_name: str, *, allow_zero: bool) -> None:
        value = getattr(policy, field_name)
        if value is None:
            return
        if not math.isfinite(value) or value < 0.0 or (value == 0.0 and not allow_zero):
            bound = ">= 0" if allow_zero else "> 0"
            raise DetectorFamilyPolicyError(f"{name}.{field_name} must be a finite value {bound} or null")

    require("solve_window_seconds", allow_zero=False)
    require("max_solve_span_seconds", allow_zero=False)
    require("cooldown_seconds", allow_zero=True)
    require("cadence_seconds", allow_zero=False)
    require("classifier_clip_seconds", allow_zero=False)
    require("classifier_clip_pre_onset_seconds", allow_zero=True)
    if policy.solve_span_policy is SolveSpanPolicy.TRIGGER_OPEN_TO_CLOSE and policy.max_solve_span_seconds is None:
        raise DetectorFamilyPolicyError(
            f"{name}.max_solve_span_seconds is required for solve_span_policy trigger_open_to_close"
        )
    is_continuous = family is DetectorFamily.CONTINUOUS_SOURCE
    if is_continuous and policy.cadence_seconds is None:
        raise DetectorFamilyPolicyError(f"{name}.cadence_seconds is required for continuous_source")
    if not is_continuous and policy.cadence_seconds is not None:
        raise DetectorFamilyPolicyError(f"{name}.cadence_seconds applies only to continuous_source; use null")
    if (
        policy.classifier_clip_seconds is not None
        and policy.classifier_clip_pre_onset_seconds is not None
        and policy.classifier_clip_pre_onset_seconds >= policy.classifier_clip_seconds
    ):
        raise DetectorFamilyPolicyError(
            f"{name}.classifier_clip_pre_onset_seconds must be < classifier_clip_seconds"
        )
