"""Classifier routing configuration: which classifiers run on which audio contexts.

Replaces the removed single-backend ``classifier_backend`` setting and the
linear ``model_chain.json`` chain file. A routing config names a set of
classifier *members* (``classifiers``), maps each audio *context*
(``detection_trigger`` / ``localized_render`` / ``omni_continuous`` /
``continuous_clip``, plus the phone-only ``field_phone``) to the members that
always run on it, attaches *chains* (stages consuming a parent
member's output — audio or in-memory embedding frames), and declares
*triggers* (side-effect hooks like speech capture, evaluated at the async
layer, never inside classifiers).

Code defaults here are authoritative. ``data/classifier_routing.json`` is
git-ignored operator state (absent means code defaults); a stale copy keeps
its old contexts and silently misses ones added later. Settings kill switches
(``birdnet_enabled`` etc.) strip members/chains/triggers after load.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from minimappr.classifiers.routing_continuous_clip_context import (
    CONTEXT_CONTINUOUS_CLIP,
    CONTINUOUS_CLIP_DEFAULT_RUN,
    DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT,
    validate_continuous_clip_context,
)
from minimappr.classifiers.routing_field_phone_context import (
    CONTEXT_FIELD_PHONE,
    FIELD_PHONE_BACKENDS,
    FIELD_PHONE_BIRDNET_MIN_CONFIDENCE,
    validate_context_member_switches,
)

logger = logging.getLogger(__name__)

KNOWN_BACKENDS = {"yamnet", "birdnet", "heuristic", "drone_head", "moonshine_stt", "t3t4_alarm"}
# Backends that consume embedding frames instead of audio: valid only as
# ``input: "embedding"`` chain stages, never in a context ``run`` list.
EMBEDDING_ONLY_BACKENDS = {"drone_head"}
# Backends whose absence drops the member with one INFO log instead of failing
# startup (optional capability, not core pipeline).
OPTIONAL_BACKENDS = {"birdnet", "moonshine_stt"}

CONTEXT_DETECTION_TRIGGER = "detection_trigger"
CONTEXT_LOCALIZED_RENDER = "localized_render"
CONTEXT_OMNI_CONTINUOUS = "omni_continuous"
SERVER_CONTEXTS = (
    CONTEXT_DETECTION_TRIGGER,
    CONTEXT_LOCALIZED_RENDER,
    CONTEXT_OMNI_CONTINUOUS,
    CONTEXT_CONTINUOUS_CLIP,
)
KNOWN_CONTEXTS = {*SERVER_CONTEXTS, CONTEXT_FIELD_PHONE}
KNOWN_TRIGGER_ACTIONS = {"speech_capture"}


@dataclass(slots=True)
class ClassifierSpec:
    member_id: str
    backend: str
    min_confidence: float = 0.0
    min_frame_fraction: float | None = None
    # Drone-head qualification gates (None = backend default of 0.0 = off):
    # a positive class must beat the negative class's clip mean by
    # ambient_margin, and the reported clip mean must clear min_mean_confidence.
    ambient_margin: float | None = None
    min_mean_confidence: float | None = None
    # Drone-head short-clip rule (None = backend default 1 = fraction only):
    # a positive class must win at least this many frames, capped at the
    # clip's frame count (drone_head.py).
    min_winning_frame_count: int | None = None
    keep_embeddings: bool = False
    # Emit a JSON-safe compact clip embedding (embedding_codec.py) that the
    # server persists with kept snippets for "find similar" retrieval.
    compact_embedding: bool = False
    model_path: str | None = None
    preprocess_profile: str | None = None


@dataclass(slots=True)
class ContextSpec:
    name: str
    run: tuple[str, ...] = ()
    interval_seconds: float | None = None
    window_seconds: float | None = None
    min_rms: float | None = None
    # field_phone only: per-member threshold replacing the member's
    # min_confidence in this context, and members (run entries or chain ids)
    # that stay configured but switched off until the user enables them.
    member_min_confidence: dict[str, float] = field(default_factory=dict)
    disabled_members: tuple[str, ...] = ()


@dataclass(slots=True)
class ChainSpec:
    """A stage attached after a parent member. ``chain_id`` must name an entry
    in ``classifiers`` (that spec provides the backend/model)."""

    chain_id: str
    after: str
    input: str = "audio"  # "audio" | "embedding"
    trigger_labels: frozenset[str] = frozenset()
    trigger_categories: frozenset[str] = frozenset()
    min_confidence: float = 0.0
    score_weight: float = 1.0


@dataclass(slots=True)
class TriggerSpec:
    trigger_id: str
    on: str
    action: str
    labels: frozenset[str] = frozenset()
    min_confidence: float = 0.0


@dataclass(slots=True)
class RoutingConfig:
    version: int = 1
    classifiers: dict[str, ClassifierSpec] = field(default_factory=dict)
    contexts: dict[str, ContextSpec] = field(default_factory=dict)
    chains: tuple[ChainSpec, ...] = ()
    triggers: tuple[TriggerSpec, ...] = ()

    def context(self, name: str) -> ContextSpec:
        return self.contexts.get(name) or ContextSpec(name=name)

    def chains_for_member(self, member_id: str) -> tuple[ChainSpec, ...]:
        return tuple(chain for chain in self.chains if chain.after == member_id)

    def triggers_for_action(self, action: str) -> tuple[TriggerSpec, ...]:
        return tuple(trigger for trigger in self.triggers if trigger.action == action)


def default_routing() -> RoutingConfig:
    """Authoritative code defaults, used whenever the routing file is absent."""
    return RoutingConfig(
        version=1,
        classifiers={
            "yamnet": ClassifierSpec(
                member_id="yamnet", backend="yamnet", min_confidence=0.25,
                keep_embeddings=True, compact_embedding=True, preprocess_profile="yamnet"
            ),
            "birdnet": ClassifierSpec(member_id="birdnet", backend="birdnet", min_confidence=0.40),
            "drone_head": ClassifierSpec(
                member_id="drone_head",
                backend="drone_head",
                min_confidence=0.50,
                min_frame_fraction=0.2,
                min_winning_frame_count=DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT,
                model_path="data/models/drone_head.onnx",
            ),
            "stt": ClassifierSpec(member_id="stt", backend="moonshine_stt"),
            "t3t4_alarm": ClassifierSpec(member_id="t3t4_alarm", backend="t3t4_alarm", min_confidence=0.5),
        },
        contexts={
            CONTEXT_DETECTION_TRIGGER: ContextSpec(
                name=CONTEXT_DETECTION_TRIGGER, run=()
            ),
            CONTEXT_LOCALIZED_RENDER: ContextSpec(
                name=CONTEXT_LOCALIZED_RENDER, run=("yamnet", "birdnet")
            ),
            CONTEXT_OMNI_CONTINUOUS: ContextSpec(
                name=CONTEXT_OMNI_CONTINUOUS,
                run=("birdnet", "t3t4_alarm"),
                interval_seconds=30.0,
                window_seconds=21.0,
                min_rms=0.001,
            ),
            CONTEXT_CONTINUOUS_CLIP: ContextSpec(
                name=CONTEXT_CONTINUOUS_CLIP, run=CONTINUOUS_CLIP_DEFAULT_RUN
            ),
            CONTEXT_FIELD_PHONE: ContextSpec(
                name=CONTEXT_FIELD_PHONE,
                run=("birdnet", "yamnet"),
                member_min_confidence={"birdnet": FIELD_PHONE_BIRDNET_MIN_CONFIDENCE},
                # YAMNet + drone head are runnable on phones but opt-in.
                disabled_members=("yamnet", "drone_head"),
            ),
        },
        chains=(
            ChainSpec(chain_id="drone_head", after="yamnet", input="embedding"),
        ),
        triggers=(
            TriggerSpec(
                trigger_id="stt_on_speech",
                on="yamnet",
                action="speech_capture",
                labels=frozenset({"speech"}),
                min_confidence=0.50,
            ),
        ),
    )


def _to_label_set(value: Any) -> frozenset[str]:
    if isinstance(value, str):
        text = value.strip().lower()
        return frozenset({text}) if text else frozenset()
    if isinstance(value, (list, tuple, set)):
        return frozenset(str(item).strip().lower() for item in value if str(item).strip())
    return frozenset()


def _parse_routing(raw: dict[str, Any], source: str) -> RoutingConfig:
    version = int(raw.get("version", 1))
    if version != 1:
        raise ValueError(f"{source}: version must be 1 (got {version})")
    classifiers: dict[str, ClassifierSpec] = {}
    for member_id, spec in (raw.get("classifiers") or {}).items():
        if not isinstance(spec, dict):
            raise ValueError(f"{source}: classifiers[{member_id!r}] must be an object")
        normalized_member_id = str(member_id).strip()
        if not normalized_member_id:
            raise ValueError(f"{source}: classifier member ids must not be empty")
        backend = str(spec.get("backend") or "").strip().lower()
        if backend not in KNOWN_BACKENDS:
            raise ValueError(
                f"{source}: classifiers[{member_id!r}].backend {backend!r} "
                f"is not one of {sorted(KNOWN_BACKENDS)}"
            )
        min_confidence = float(spec.get("min_confidence", 0.0) or 0.0)
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError(
                f"{source}: classifiers[{member_id!r}].min_confidence must be in [0, 1]"
            )
        min_frame_fraction: float | None = None
        if spec.get("min_frame_fraction") is not None:
            min_frame_fraction = float(spec["min_frame_fraction"])
            if not 0.0 <= min_frame_fraction <= 1.0:
                raise ValueError(
                    f"{source}: classifiers[{member_id!r}].min_frame_fraction must be in [0, 1]"
                )
        optional_unit_fields: dict[str, float | None] = {}
        for field_name in ("ambient_margin", "min_mean_confidence"):
            optional_unit_fields[field_name] = None
            if spec.get(field_name) is not None:
                parsed = float(spec[field_name])
                if not 0.0 <= parsed <= 1.0:
                    raise ValueError(
                        f"{source}: classifiers[{member_id!r}].{field_name} must be in [0, 1]"
                    )
                optional_unit_fields[field_name] = parsed
        min_winning_frame_count: int | None = None
        if spec.get("min_winning_frame_count") is not None:
            raw_count = spec["min_winning_frame_count"]
            if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count < 1:
                raise ValueError(
                    f"{source}: classifiers[{member_id!r}].min_winning_frame_count must be an integer >= 1"
                )
            min_winning_frame_count = raw_count
        classifiers[normalized_member_id] = ClassifierSpec(
            member_id=normalized_member_id,
            backend=backend,
            min_confidence=min_confidence,
            min_frame_fraction=min_frame_fraction,
            ambient_margin=optional_unit_fields["ambient_margin"],
            min_mean_confidence=optional_unit_fields["min_mean_confidence"],
            min_winning_frame_count=min_winning_frame_count,
            keep_embeddings=bool(spec.get("keep_embeddings", False)),
            compact_embedding=bool(spec.get("compact_embedding", False)),
            model_path=(str(spec["model_path"]) if spec.get("model_path") else None),
            preprocess_profile=(
                str(spec["preprocess_profile"]).strip()
                if spec.get("preprocess_profile") else None
            ),
        )

    contexts: dict[str, ContextSpec] = {}
    for name, spec in (raw.get("contexts") or {}).items():
        if not isinstance(spec, dict):
            raise ValueError(f"{source}: contexts[{name!r}] must be an object")
        if str(name) not in KNOWN_CONTEXTS:
            raise ValueError(
                f"{source}: contexts[{name!r}] is not one of {sorted(KNOWN_CONTEXTS)}"
            )
        run = spec.get("run", [])
        if not isinstance(run, list):
            raise ValueError(f"{source}: contexts[{name!r}].run must be a list")
        for member_id in run:
            member = classifiers.get(str(member_id))
            if member is None:
                raise ValueError(
                    f"{source}: contexts[{name!r}].run references unknown classifier {member_id!r}"
                )
            if member.backend in EMBEDDING_ONLY_BACKENDS:
                raise ValueError(
                    f"{source}: classifier {member_id!r} ({member.backend}) is embedding-only "
                    f"and cannot appear in contexts[{name!r}].run — attach it as a chain with "
                    'input: "embedding"'
                )
        interval_seconds = (
            float(spec["interval_seconds"]) if spec.get("interval_seconds") is not None else None
        )
        window_seconds = (
            float(spec["window_seconds"]) if spec.get("window_seconds") is not None else None
        )
        min_rms = float(spec["min_rms"]) if spec.get("min_rms") is not None else None
        if interval_seconds is not None and interval_seconds <= 0.0:
            raise ValueError(f"{source}: contexts[{name!r}].interval_seconds must be > 0")
        if window_seconds is not None and window_seconds <= 0.0:
            raise ValueError(f"{source}: contexts[{name!r}].window_seconds must be > 0")
        if min_rms is not None and min_rms < 0.0:
            raise ValueError(f"{source}: contexts[{name!r}].min_rms must be >= 0")
        member_min_confidence = spec.get("member_min_confidence") or {}
        if not isinstance(member_min_confidence, dict):
            raise ValueError(f"{source}: contexts[{name!r}].member_min_confidence must be an object")
        disabled_members = spec.get("disabled_members") or []
        if not isinstance(disabled_members, list):
            raise ValueError(f"{source}: contexts[{name!r}].disabled_members must be a list")
        parsed_member_min_confidence: dict[str, float] = {}
        for member_id, threshold in member_min_confidence.items():
            parsed_threshold = float(threshold)
            if not 0.0 <= parsed_threshold <= 1.0:
                raise ValueError(
                    f"{source}: contexts[{name!r}].member_min_confidence[{member_id!r}] must be in [0, 1]"
                )
            parsed_member_min_confidence[str(member_id)] = parsed_threshold
        contexts[str(name)] = ContextSpec(
            name=str(name),
            run=tuple(str(member_id) for member_id in run),
            interval_seconds=interval_seconds,
            window_seconds=window_seconds,
            min_rms=min_rms,
            member_min_confidence=parsed_member_min_confidence,
            disabled_members=tuple(str(member_id) for member_id in disabled_members),
        )

    chains: list[ChainSpec] = []
    for item in raw.get("chains") or []:
        if not isinstance(item, dict):
            raise ValueError(f"{source}: chains entries must be objects")
        chain_id = str(item.get("id") or "").strip()
        if chain_id not in classifiers:
            raise ValueError(
                f"{source}: chain {chain_id!r} must name an entry in classifiers"
            )
        input_kind = str(item.get("input") or "audio").strip().lower()
        if input_kind not in {"audio", "embedding"}:
            raise ValueError(f"{source}: chain {chain_id!r} input must be 'audio' or 'embedding'")
        if classifiers[chain_id].backend in EMBEDDING_ONLY_BACKENDS and input_kind != "embedding":
            raise ValueError(
                f"{source}: chain {chain_id!r} backend is embedding-only; input must be 'embedding'"
            )
        after = str(item.get("after") or "").strip()
        if after not in classifiers:
            raise ValueError(
                f"{source}: chain {chain_id!r}.after references unknown classifier {after!r}"
            )
        if after == chain_id:
            raise ValueError(f"{source}: chain {chain_id!r} cannot run after itself")
        min_confidence = float(item.get("min_confidence", 0.0) or 0.0)
        score_weight = float(item.get("score_weight", 1.0) or 1.0)
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError(f"{source}: chain {chain_id!r}.min_confidence must be in [0, 1]")
        if score_weight < 0.0:
            raise ValueError(f"{source}: chain {chain_id!r}.score_weight must be >= 0")
        chains.append(
            ChainSpec(
                chain_id=chain_id,
                after=after,
                input=input_kind,
                trigger_labels=_to_label_set(item.get("trigger_labels")),
                trigger_categories=_to_label_set(item.get("trigger_categories")),
                min_confidence=min_confidence,
                score_weight=score_weight,
            )
        )

    triggers: list[TriggerSpec] = []
    for item in raw.get("triggers") or []:
        if not isinstance(item, dict):
            raise ValueError(f"{source}: triggers entries must be objects")
        trigger_id = str(item.get("id") or "").strip()
        on = str(item.get("on") or "").strip()
        action = str(item.get("action") or "").strip()
        if not trigger_id:
            raise ValueError(f"{source}: trigger id must not be empty")
        if on not in classifiers:
            raise ValueError(f"{source}: trigger {trigger_id!r}.on references unknown classifier {on!r}")
        if action not in KNOWN_TRIGGER_ACTIONS:
            raise ValueError(
                f"{source}: trigger {trigger_id!r}.action is not one of {sorted(KNOWN_TRIGGER_ACTIONS)}"
            )
        min_confidence = float(item.get("min_confidence", 0.0) or 0.0)
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError(f"{source}: trigger {trigger_id!r}.min_confidence must be in [0, 1]")
        triggers.append(
            TriggerSpec(
                trigger_id=trigger_id,
                on=on,
                action=action,
                labels=_to_label_set(item.get("labels")),
                min_confidence=min_confidence,
            )
        )

    for context in contexts.values():
        validate_context_member_switches(context, classifiers, chains, source)
        validate_continuous_clip_context(context, source)

    return RoutingConfig(
        version=version,
        classifiers=classifiers,
        contexts=contexts,
        chains=tuple(chains),
        triggers=tuple(triggers),
    )


def routing_to_dict(routing: RoutingConfig) -> dict[str, Any]:
    """Serialize a routing config into the stable API/file representation."""
    classifiers: dict[str, dict[str, Any]] = {}
    for member_id, spec in routing.classifiers.items():
        value: dict[str, Any] = {
            "backend": spec.backend,
            "min_confidence": spec.min_confidence,
            "keep_embeddings": spec.keep_embeddings,
        }
        # Emitted only when on so pre-existing routing documents and the
        # Rust parity vectors round-trip byte-identically.
        if spec.compact_embedding:
            value["compact_embedding"] = True
        if spec.min_frame_fraction is not None:
            value["min_frame_fraction"] = spec.min_frame_fraction
        if spec.ambient_margin is not None:
            value["ambient_margin"] = spec.ambient_margin
        if spec.min_mean_confidence is not None:
            value["min_mean_confidence"] = spec.min_mean_confidence
        if spec.min_winning_frame_count is not None:
            value["min_winning_frame_count"] = spec.min_winning_frame_count
        if spec.model_path is not None:
            value["model_path"] = spec.model_path
        if spec.preprocess_profile is not None:
            value["preprocess_profile"] = spec.preprocess_profile
        classifiers[member_id] = value

    contexts: dict[str, dict[str, Any]] = {}
    for name, spec in routing.contexts.items():
        value: dict[str, Any] = {"run": list(spec.run)}
        if spec.interval_seconds is not None:
            value["interval_seconds"] = spec.interval_seconds
        if spec.window_seconds is not None:
            value["window_seconds"] = spec.window_seconds
        if spec.min_rms is not None:
            value["min_rms"] = spec.min_rms
        if spec.member_min_confidence:
            value["member_min_confidence"] = dict(spec.member_min_confidence)
        if spec.disabled_members:
            value["disabled_members"] = list(spec.disabled_members)
        contexts[name] = value

    return {
        "version": routing.version,
        "classifiers": classifiers,
        "contexts": contexts,
        "chains": [
            {
                "id": chain.chain_id,
                "after": chain.after,
                "input": chain.input,
                "trigger_labels": sorted(chain.trigger_labels),
                "trigger_categories": sorted(chain.trigger_categories),
                "min_confidence": chain.min_confidence,
                "score_weight": chain.score_weight,
            }
            for chain in routing.chains
        ],
        "triggers": [
            {
                "id": trigger.trigger_id,
                "on": trigger.on,
                "action": trigger.action,
                "labels": sorted(trigger.labels),
                "min_confidence": trigger.min_confidence,
            }
            for trigger in routing.triggers
        ],
    }


def load_routing_file(path: Path) -> RoutingConfig:
    """Load a routing config from ``path``; missing file yields code defaults.

    A malformed file raises: silently substituting defaults would change which
    models run on live audio.
    """
    if not path.exists():
        return default_routing()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to parse classifier routing config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Classifier routing config {path} must be a JSON object")
    return parse_routing_document(raw, source=str(path))


def parse_routing_document(raw: dict[str, Any], *, source: str = "routing config") -> RoutingConfig:
    """Validate an in-memory routing document for the API and tests."""
    if not isinstance(raw, dict):
        raise ValueError(f"Classifier routing config {source} must be a JSON object")
    return _parse_routing(raw, source=source)


def apply_settings(routing: RoutingConfig, settings: Any) -> RoutingConfig:
    """Overlay Settings kill switches and threshold overrides onto ``routing``.

    ``birdnet_enabled=False`` strips birdnet members from every context;
    ``drone_head_enabled=False`` strips drone_head chains; ``stt_enabled=False``
    strips ``speech_capture`` triggers. Threshold settings override the matching
    spec fields so the PATCHable knobs stay live without editing the JSON.
    """
    classifiers = dict(routing.classifiers)

    def _member_disabled(member_id: str) -> bool:
        spec = classifiers.get(member_id)
        if spec is None:
            return True
        if spec.backend == "birdnet" and not getattr(settings, "birdnet_enabled", True):
            return True
        if spec.backend == "t3t4_alarm" and not getattr(settings, "t3t4_enabled", True):
            return True
        return False

    contexts = {
        name: replace(
            ctx, run=tuple(member for member in ctx.run if not _member_disabled(member))
        )
        for name, ctx in routing.contexts.items()
    }

    chains = tuple(
        chain
        for chain in routing.chains
        if not (
            classifiers.get(chain.chain_id) is not None
            and classifiers[chain.chain_id].backend == "drone_head"
            and not getattr(settings, "drone_head_enabled", True)
        )
        and not _member_disabled(chain.chain_id)
    )

    triggers = tuple(
        trigger
        for trigger in routing.triggers
        if not (trigger.action == "speech_capture" and not getattr(settings, "stt_enabled", True))
    )

    for member_id, spec in list(classifiers.items()):
        if spec.backend == "drone_head":
            classifiers[member_id] = replace(
                spec,
                min_confidence=float(
                    getattr(settings, "drone_head_min_confidence", spec.min_confidence)
                ),
                min_frame_fraction=float(
                    getattr(
                        settings,
                        "drone_head_min_frame_fraction",
                        spec.min_frame_fraction if spec.min_frame_fraction is not None else 0.2,
                    )
                ),
                ambient_margin=float(
                    getattr(
                        settings,
                        "drone_head_ambient_margin",
                        spec.ambient_margin if spec.ambient_margin is not None else 0.0,
                    )
                ),
                min_mean_confidence=float(
                    getattr(
                        settings,
                        "drone_head_min_mean_confidence",
                        spec.min_mean_confidence if spec.min_mean_confidence is not None else 0.0,
                    )
                ),
                min_winning_frame_count=int(
                    getattr(
                        settings,
                        "drone_head_min_winning_frame_count",
                        spec.min_winning_frame_count if spec.min_winning_frame_count is not None else 1,
                    )
                ),
                model_path=str(
                    getattr(settings, "drone_head_model_path", spec.model_path or "")
                )
                or spec.model_path,
            )
        if spec.backend == "t3t4_alarm":
            classifiers[member_id] = replace(
                spec,
                min_confidence=float(
                    getattr(settings, "t3t4_min_confidence", spec.min_confidence)
                ),
            )

    triggers = tuple(
        replace(
            trigger,
            min_confidence=float(
                getattr(settings, "stt_trigger_min_confidence", trigger.min_confidence)
            ),
        )
        if trigger.action == "speech_capture"
        else trigger
        for trigger in triggers
    )

    omni = contexts.get(CONTEXT_OMNI_CONTINUOUS)
    if omni is not None:
        contexts[CONTEXT_OMNI_CONTINUOUS] = replace(
            omni,
            interval_seconds=float(
                getattr(settings, "omni_scan_interval_seconds", omni.interval_seconds or 30.0)
            ),
            window_seconds=float(
                getattr(settings, "omni_scan_window_seconds", omni.window_seconds or 15.0)
            ),
            min_rms=float(getattr(settings, "omni_scan_min_rms", omni.min_rms or 0.0)),
        )

    migrated = RoutingConfig(
        version=routing.version,
        classifiers=classifiers,
        contexts=contexts,
        chains=chains,
        triggers=triggers,
    )
    # --- Field Mode W3-birdnet-cutover --- carry BirdNET thresholds/labels to
    # V3 (in memory; the routing file stays v2.4). No-op under v2.4.
    from minimappr.classifiers.birdnet_v3_label_migration import migrate_routing_for_birdnet_v3  # noqa: PLC0415

    return migrate_routing_for_birdnet_v3(migrated, settings)
    # --- end Field Mode W3-birdnet-cutover ---


def load_routing(settings: Any) -> RoutingConfig:
    """Load the routing config named by settings and apply its kill switches."""
    path = Path(getattr(settings, "classifier_routing_config_path", "data/classifier_routing.json"))
    return apply_settings(load_routing_file(path), settings)


__all__ = [
    "CONTEXT_CONTINUOUS_CLIP",
    "CONTEXT_DETECTION_TRIGGER",
    "CONTEXT_FIELD_PHONE",
    "CONTEXT_LOCALIZED_RENDER",
    "CONTEXT_OMNI_CONTINUOUS",
    "ChainSpec",
    "ClassifierSpec",
    "ContextSpec",
    "EMBEDDING_ONLY_BACKENDS",
    "FIELD_PHONE_BACKENDS",
    "FIELD_PHONE_BIRDNET_MIN_CONFIDENCE",
    "KNOWN_BACKENDS",
    "KNOWN_CONTEXTS",
    "OPTIONAL_BACKENDS",
    "RoutingConfig",
    "SERVER_CONTEXTS",
    "TriggerSpec",
    "apply_settings",
    "default_routing",
    "load_routing",
    "load_routing_file",
    "parse_routing_document",
    "routing_to_dict",
]
