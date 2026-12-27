"""Rule-based policy models for operator-managed snippet and artifact cleanup."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from minimappr.cleanup_policy_keys import CleanupPolicyError, ignored_policy_keys, object_without_repeated_keys
from minimappr.core.retention_limits import LONGEST_RETENTION_SECONDS


# A cleanup context without BirdNET provenance (rows written before the V3
# cutover, label-only lookups) was scored by v2.4, the only model before V3.
RETENTION_CONTEXT_DEFAULT_BIRDNET_MODEL_VERSION = "2.4"


# Set for a label that a person confirmed: it is certain, on no classifier's scale.
_LABEL_IS_CONFIRMED_KEY = "label_is_confirmed"
_CERTAIN = 1.0


def _normalize_text(value: str | None) -> str:
    return (value or "").strip().lower()


def _optional_max_age_seconds(value: object, *, field_name: str) -> int | None:
    if value is None:
        return None
    # ``true`` would be one second, which deletes what somebody meant to keep.
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a number of seconds")
    # A number that large means "for ever"; a longer time cannot be stored.
    parsed = LONGEST_RETENTION_SECONDS if value == math.inf else min(int(value), LONGEST_RETENTION_SECONDS)
    if parsed < 0:
        raise ValueError(f"{field_name} must be >= 0 when provided")
    return parsed


def _optional_confidence(value: object, *, field_name: str) -> float | None:
    if value is None:
        return None
    parsed = float(value)
    # Every comparison with NaN is false: such a rule would match any confidence.
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must be a number")
    return parsed


def _optional_bool(value: object) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


@dataclass(slots=True)
class CleanupDefaults:
    snippet_max_age_seconds: int
    artifact_max_age_seconds: int

    def __post_init__(self) -> None:
        if self.snippet_max_age_seconds < 0:
            raise ValueError("snippet_max_age_seconds must be >= 0")
        if self.artifact_max_age_seconds < 0:
            raise ValueError("artifact_max_age_seconds must be >= 0")

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        default_snippet_max_age_seconds: int,
        default_artifact_max_age_seconds: int,
    ) -> "CleanupDefaults":
        def max_age_seconds(field_name: str, default_seconds: int) -> int:
            stated = payload.get(field_name, payload.get(f"default_{field_name}"))
            parsed = _optional_max_age_seconds(stated, field_name=field_name)
            return default_seconds if parsed is None else parsed

        return cls(
            snippet_max_age_seconds=max_age_seconds("snippet_max_age_seconds", default_snippet_max_age_seconds),
            artifact_max_age_seconds=max_age_seconds("artifact_max_age_seconds", default_artifact_max_age_seconds),
        )


@dataclass(slots=True)
class RetentionMatchCriteria:
    label: str | None = None
    classifier: str | None = None
    label_source: str | None = None
    retention_tier: str | None = None
    trigger_source: str | None = None
    review_state: str | None = None
    confidence_min: float | None = None
    confidence_max: float | None = None
    # BirdNET model version that scored the row ("2.4" / "3.0"). v2.4 and V3
    # confidences sit on different scales, so a confidence-gated BirdNET rule
    # must only judge rows scored on its own scale (W3-birdnet-cutover).
    birdnet_model_version: str | None = None

    def __post_init__(self) -> None:
        if self.birdnet_model_version is not None:
            self.birdnet_model_version = _normalize_text(self.birdnet_model_version)
        if self.label is not None:
            self.label = _normalize_text(self.label)
        if self.classifier is not None:
            self.classifier = _normalize_text(self.classifier)
        if self.label_source is not None:
            self.label_source = _normalize_text(self.label_source)
        if self.retention_tier is not None:
            self.retention_tier = _normalize_text(self.retention_tier)
        if self.trigger_source is not None:
            self.trigger_source = _normalize_text(self.trigger_source)
        if self.review_state is not None:
            self.review_state = _normalize_text(self.review_state)
        if self.confidence_min is not None and self.confidence_max is not None:
            if self.confidence_min > self.confidence_max:
                raise ValueError("confidence_min must be <= confidence_max")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RetentionMatchCriteria":
        return cls(
            label=payload.get("label"),
            classifier=payload.get("classifier"),
            label_source=payload.get("label_source"),
            retention_tier=payload.get("retention_tier"),
            trigger_source=payload.get("trigger_source"),
            review_state=payload.get("review_state"),
            confidence_min=_optional_confidence(payload.get("confidence_min"), field_name="confidence_min"),
            confidence_max=_optional_confidence(payload.get("confidence_max"), field_name="confidence_max"),
            birdnet_model_version=(
                str(payload["birdnet_model_version"]) if payload.get("birdnet_model_version") is not None else None
            ),
        )

    def matches(self, context: dict[str, Any]) -> bool:
        if self.label is not None and _normalize_text(str(context.get("label"))) != self.label:
            return False
        if self.classifier is not None and _normalize_text(str(context.get("classifier"))) != self.classifier:
            return False
        if self.label_source is not None and _normalize_text(str(context.get("label_source"))) != self.label_source:
            return False
        if self.retention_tier is not None and _normalize_text(str(context.get("retention_tier"))) != self.retention_tier:
            return False
        if self.trigger_source is not None and _normalize_text(str(context.get("trigger_source"))) != self.trigger_source:
            return False
        if self.review_state is not None and _normalize_text(str(context.get("review_state"))) != self.review_state:
            return False
        if self.birdnet_model_version is not None and not context.get(_LABEL_IS_CONFIRMED_KEY):
            context_model_version = _normalize_text(
                str(context.get("birdnet_model_version") or RETENTION_CONTEXT_DEFAULT_BIRDNET_MODEL_VERSION)
            )
            if context_model_version != self.birdnet_model_version:
                return False
        confidence = context.get("confidence")
        if self.confidence_min is not None:
            if confidence is None or float(confidence) < self.confidence_min:
                return False
        if self.confidence_max is not None:
            if confidence is None or float(confidence) > self.confidence_max:
                return False
        return True


@dataclass(slots=True)
class RetentionActions:
    snippet_max_age_seconds: int | None = None
    artifact_max_age_seconds: int | None = None
    keep_snippets: bool | None = None
    keep_artifacts: bool | None = None

    def __post_init__(self) -> None:
        if self.snippet_max_age_seconds is not None and self.snippet_max_age_seconds < 0:
            raise ValueError("snippet_max_age_seconds must be >= 0 when provided")
        if self.artifact_max_age_seconds is not None and self.artifact_max_age_seconds < 0:
            raise ValueError("artifact_max_age_seconds must be >= 0 when provided")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RetentionActions":
        return cls(
            snippet_max_age_seconds=_optional_max_age_seconds(payload.get("snippet_max_age_seconds"), field_name="snippet_max_age_seconds"),
            artifact_max_age_seconds=_optional_max_age_seconds(payload.get("artifact_max_age_seconds"), field_name="artifact_max_age_seconds"),
            keep_snippets=_optional_bool(payload.get("keep_snippets")),
            keep_artifacts=_optional_bool(payload.get("keep_artifacts")),
        )

    def limits_file(self, max_age_field: str) -> bool:
        keep = self.keep_snippets if max_age_field == "snippet_max_age_seconds" else self.keep_artifacts
        return keep is not None or getattr(self, max_age_field) is not None

    @property
    def limits_any_file(self) -> bool:
        return self.limits_file("snippet_max_age_seconds") or self.limits_file("artifact_max_age_seconds")


@dataclass(slots=True)
class RetentionRule:
    rule_id: str
    priority: int = 0
    match: RetentionMatchCriteria = field(default_factory=RetentionMatchCriteria)
    actions: RetentionActions = field(default_factory=RetentionActions)
    # From the policy file, not one of the server's own defaults.
    is_set_by_operator: bool = False
    # As ``ignored_policy_keys`` names them.
    ignored_keys: tuple[str, ...] = ()
    # An ignored key may be the one that keeps the audio, or that limits "keep nothing" to other calls.
    may_be_meant_to_keep_snippets: bool = False

    def __post_init__(self) -> None:
        self.rule_id = self.rule_id.strip()
        if not self.rule_id:
            raise ValueError("Retention rule id must not be empty")

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, fallback_rule_id: str) -> "RetentionRule":
        rule_id = str(payload.get("id", payload.get("rule_id", fallback_rule_id)))
        ignored_in_rule = ignored_policy_keys(
            payload, known_keys=frozenset({"id", "rule_id", "priority", "match", "actions"}), where=f"rule {rule_id!r}"
        )
        match_payload = payload.get("match", {})
        actions_payload = payload.get("actions", {})
        if not isinstance(match_payload, dict):
            raise ValueError("Retention rule match must be an object")
        if not isinstance(actions_payload, dict):
            raise ValueError("Retention rule actions must be an object")
        ignored_in_match = ignored_policy_keys(
            match_payload,
            known_keys=frozenset(RetentionMatchCriteria.__dataclass_fields__),
            where=f"the match of rule {rule_id!r}",
        )
        extent_is_unknown = bool(ignored_in_match or (ignored_in_rule and "match" not in payload))
        return cls._with_actions(
            actions_payload,
            where=f"the actions of rule {rule_id!r}",
            ignored_elsewhere=ignored_in_rule + ignored_in_match,
            extent_is_unknown=extent_is_unknown,
            rule_id=rule_id,
            priority=int(payload.get("priority", 0)),
            match=RetentionMatchCriteria.from_dict(match_payload),
        )

    @classmethod
    def for_label(cls, raw_label: str, actions_payload: dict[str, Any]) -> "RetentionRule":
        """An entry of the earlier ``keep_labels`` schema."""
        label = _normalize_text(raw_label)
        return cls._with_actions(
            actions_payload,
            where=f"the keep_labels entry {raw_label!r}",
            rule_id=f"legacy-label-{label}",
            match=RetentionMatchCriteria(label=label),
        )

    @classmethod
    def _with_actions(
        cls,
        payload: dict[str, Any],
        *,
        where: str,
        ignored_elsewhere: tuple[str, ...] = (),
        extent_is_unknown: bool = False,
        **rule_fields: Any,
    ) -> "RetentionRule":
        known_keys = frozenset(RetentionActions.__dataclass_fields__)
        ignored_keys = ignored_elsewhere + ignored_policy_keys(payload, known_keys=known_keys, where=where)
        if not ignored_keys and not known_keys & payload.keys():
            raise ValueError(f"{where} say nothing")
        actions = RetentionActions.from_dict(payload)
        surely_keeps_nothing = (
            actions.snippet_max_age_seconds == 0 and not actions.keep_snippets and not extent_is_unknown
        )
        return cls(
            actions=actions,
            ignored_keys=ignored_keys,
            may_be_meant_to_keep_snippets=bool(ignored_keys) and not surely_keeps_nothing,
            **rule_fields,
        )


@dataclass(slots=True)
class CleanupDecision:
    snippet_max_age_seconds: int | None
    artifact_max_age_seconds: int | None


def _confirmed_label_context(context: dict[str, Any]) -> dict[str, Any] | None:
    """The call as the person who confirmed it named it; a proposal in any other state counts for nothing."""
    if _normalize_text(context.get("review_state")) != "confirmed":
        return None
    return {
        **context,
        "label": context.get("review_label") or context.get("label"),
        "confidence": _CERTAIN,
        _LABEL_IS_CONFIRMED_KEY: True,
    }


@dataclass(slots=True)
class CleanupPolicy:
    version: int
    defaults: CleanupDefaults
    rules: list[RetentionRule] = field(default_factory=list)
    # Ignored outside the rules: whole rules may be among them.
    ignored_file_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.version < 1:
            raise ValueError("Cleanup policy version must be >= 1")
        self.rules = sorted(self.rules, key=lambda rule: (rule.priority, rule.rule_id))

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        default_snippet_max_age_seconds: int,
        default_artifact_max_age_seconds: int,
    ) -> "CleanupPolicy":
        ages = frozenset(CleanupDefaults.__dataclass_fields__)
        ages |= {f"default_{name}" for name in ages}
        statements = ages | {"defaults", "rules", "keep_labels"}
        ignored_file_keys = ignored_policy_keys(payload, known_keys=statements | {"version"}, where="the file")
        if not ignored_file_keys and not statements & payload.keys():
            raise ValueError("it says nothing; for no rules, write {\"rules\": []} or remove the file")
        version = int(payload.get("version", 1))
        defaults_payload = payload.get("defaults")
        if defaults_payload is not None and not isinstance(defaults_payload, dict):
            raise ValueError("defaults must be an object when provided")
        ignored_file_keys += ignored_policy_keys(defaults_payload or {}, known_keys=ages, where="defaults")
        defaults = CleanupDefaults.from_dict(
            defaults_payload or payload,
            default_snippet_max_age_seconds=default_snippet_max_age_seconds,
            default_artifact_max_age_seconds=default_artifact_max_age_seconds,
        )

        rules: list[RetentionRule] = []
        rules_payload = payload.get("rules", [])
        if rules_payload is not None:
            if not isinstance(rules_payload, list):
                raise ValueError("rules must be a list when provided")
            for index, rule_payload in enumerate(rules_payload):
                if not isinstance(rule_payload, dict):
                    raise ValueError(f"Retention rule at index {index} must be an object")
                rules.append(RetentionRule.from_dict(rule_payload, fallback_rule_id=f"rule-{index}"))

        # Backward-compatible loader for the earlier keep_labels schema.
        keep_labels_raw = payload.get("keep_labels", {})
        if keep_labels_raw:
            if not isinstance(keep_labels_raw, dict):
                raise ValueError("keep_labels must be an object when provided")
            for raw_label, override_payload in keep_labels_raw.items():
                if not _normalize_text(raw_label):
                    continue
                if not isinstance(override_payload, dict):
                    raise ValueError(f"keep_labels entry for {raw_label!r} must be an object")
                rules.append(RetentionRule.for_label(raw_label, override_payload))

        return cls(version=version, defaults=defaults, rules=rules, ignored_file_keys=ignored_file_keys)

    @classmethod
    def from_file(
        cls,
        path: Path,
        *,
        default_snippet_max_age_seconds: int,
        default_artifact_max_age_seconds: int,
    ) -> "CleanupPolicy":
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return cls(
                version=1,
                defaults=CleanupDefaults(
                    snippet_max_age_seconds=default_snippet_max_age_seconds,
                    artifact_max_age_seconds=default_artifact_max_age_seconds,
                ),
            )
        except (OSError, UnicodeDecodeError) as error:
            raise CleanupPolicyError(f"{path} cannot be read: {error}") from error
        try:
            payload = json.loads(text, object_pairs_hook=object_without_repeated_keys)
            if not isinstance(payload, dict):
                raise ValueError("it must be a JSON object")
            return cls.from_dict(
                payload,
                default_snippet_max_age_seconds=default_snippet_max_age_seconds,
                default_artifact_max_age_seconds=default_artifact_max_age_seconds,
            )
        # A list or text where a number belongs, or lists within lists without end.
        except (ValueError, TypeError, OverflowError, AttributeError, RecursionError) as error:
            raise CleanupPolicyError(f"{path} is not a valid retention policy: {error}") from error

    @property
    def ignored_keys(self) -> tuple[str, ...]:
        # A rule and its copies for another model (``migrate_retention_rules_for_birdnet_v3``) share theirs.
        in_rules = (key for rule in self.rules for key in rule.ignored_keys)
        return tuple(dict.fromkeys((*self.ignored_file_keys, *in_rules)))

    def require_no_ignored_keys(self, path: Path) -> None:
        """For whoever deletes: an ignored key may be the one that protects something."""
        if self.ignored_keys:
            raise CleanupPolicyError(f"{path} has unknown keys, which are ignored: {', '.join(self.ignored_keys)}")

    def matching_rules(self, context: dict[str, Any]) -> list[RetentionRule]:
        return [rule for rule in self.rules if rule.match.matches(context)]

    def resolve_for_context(self, context: dict[str, Any]) -> CleanupDecision:
        """The model's label decides. Rules for the label a person confirmed can only lengthen that."""
        decision = self._resolve_for_label(context)
        confirmed_context = _confirmed_label_context(context)
        if confirmed_context is None:
            return decision
        label_rules = [rule for rule in self.matching_rules(confirmed_context) if rule.match.label is not None]
        confirmed_decision = self._resolve_for_label(confirmed_context) if label_rules else decision
        for max_age_field in CleanupDecision.__dataclass_fields__:
            if any(rule.actions.limits_file(max_age_field) for rule in label_rules):
                ages = getattr(decision, max_age_field), getattr(confirmed_decision, max_age_field)
                setattr(decision, max_age_field, None if None in ages else max(ages))
        return decision

    def _resolve_for_label(self, context: dict[str, Any]) -> CleanupDecision:
        snippet_max_age_seconds = self.defaults.snippet_max_age_seconds
        artifact_max_age_seconds = self.defaults.artifact_max_age_seconds
        keep_snippets = False
        keep_artifacts = False

        rules = self.matching_rules(context)
        for rule in rules:
            if rule.actions.snippet_max_age_seconds is not None:
                snippet_max_age_seconds = rule.actions.snippet_max_age_seconds
            if rule.actions.artifact_max_age_seconds is not None:
                artifact_max_age_seconds = rule.actions.artifact_max_age_seconds
            if rule.actions.keep_snippets is not None:
                keep_snippets = rule.actions.keep_snippets
            if rule.actions.keep_artifacts is not None:
                keep_artifacts = rule.actions.keep_artifacts

        if snippet_max_age_seconds == 0 and self._may_be_meant_to_keep_snippets(rules):
            keep_snippets = True
        return CleanupDecision(
            snippet_max_age_seconds=None if keep_snippets else snippet_max_age_seconds,
            artifact_max_age_seconds=None if keep_artifacts else artifact_max_age_seconds,
        )

    def _may_be_meant_to_keep_snippets(self, matching_rules: list[RetentionRule]) -> bool:
        """Whether "keep nothing" may be wrong because of an ignored key. A lost recording cannot be
        brought back; one saved in doubt goes at the first cleanup after the file is repaired."""
        if any(rule.may_be_meant_to_keep_snippets for rule in matching_rules):
            return True
        return bool(self.ignored_file_keys) and not any(
            rule.is_set_by_operator and rule.actions.snippet_max_age_seconds == 0 for rule in matching_rules
        )

    @property
    def operator_may_keep_files(self) -> bool:
        return any(rule.is_set_by_operator and rule.actions.limits_any_file for rule in self.rules)

    def operator_keeps_file(self, context: dict[str, Any], *, max_age_field: str, age_seconds: float) -> bool:
        """Whether a rule of the policy file still keeps a file whose row has reached its own age limit."""
        for label_context in (context, _confirmed_label_context(context)):
            if label_context is None or not any(
                rule.is_set_by_operator and rule.actions.limits_file(max_age_field)
                for rule in self.matching_rules(label_context)
            ):
                continue
            max_age_seconds = getattr(self._resolve_for_label(label_context), max_age_field)
            if max_age_seconds is None or age_seconds < max_age_seconds:
                return True
        return False

    def snippet_max_age_seconds_for_label(self, label: str | None) -> int | None:
        return self.resolve_for_context({"label": label}).snippet_max_age_seconds

    def artifact_max_age_seconds_for_label(self, label: str | None) -> int | None:
        return self.resolve_for_context({"label": label}).artifact_max_age_seconds
