"""Validation and merge rules for ``PATCH /api/v1/pipeline/nodes/{id}/audio``.

A node audio override has two stored shapes, mirroring the Rust sidecar's
``NodeAudioConfig``: an explicit ``stages`` chain, or the legacy flat fields
(``mic_gains_db``/``hp_hz``/``lp_hz``), which are also expanded into ``stages``
when channel gains are present. The PATCH is a partial update: a field left
out keeps its stored value, and a new ``hp_hz``/``lp_hz`` is applied to the
stored chain instead of being dropped because a chain already exists.

``smoothing`` is accepted only as ``"off"``: no DSP chain (Python ingest or the
Rust sidecar) implements it, and storing it would claim an effect that never
happens. An EMA over raw samples would also be a low-pass that smears onsets,
which TDOA needs sharp.

The overrides are persisted in the config overrides file (``node_audio_overrides``)
so they survive a restart and reach a split ingest process at its next start.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
from fastapi import HTTPException

from minimappr.config import Settings
from minimappr.models import NodeAudioOverride
from minimappr.settings_store import load_overrides, save_overrides

NODE_AUDIO_OVERRIDES_SETTING_KEY = "node_audio_overrides"
CHANNEL_GAIN_DB_LIMIT = 60.0
# Butterworth order for filters created from the legacy hp_hz/lp_hz fields;
# matches NodePreprocessorFactory's flat-field chain and the sidecar.
LEGACY_FILTER_ORDER = 4
DEFAULT_STAGE_FILTER_ORDER = 4
_LEGACY_FLAT_KEYS = ("mic_gains_db", "channel_gains_db", "hp_hz", "lp_hz")
_SUPPORTED_SMOOTHING_VALUES = frozenset({"off"})


def _validate_stage_float(raw_value: object, *, stage_index: int, field_name: str) -> float:
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise HTTPException(
            status_code=422,
            detail=f"stages[{stage_index}].{field_name} must be a number",
        )
    value = float(raw_value)
    if not np.isfinite(value):
        raise HTTPException(
            status_code=422,
            detail=f"stages[{stage_index}].{field_name} must be finite",
        )
    return value


def _validate_stage_order(raw_value: object | None, *, stage_index: int) -> int:
    if raw_value is None:
        return DEFAULT_STAGE_FILTER_ORDER
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise HTTPException(
            status_code=422,
            detail=f"stages[{stage_index}].order must be an integer in [2, 8]",
        )
    order = float(raw_value)
    if not np.isfinite(order) or not order.is_integer():
        raise HTTPException(
            status_code=422,
            detail=f"stages[{stage_index}].order must be an integer in [2, 8]",
        )
    order_int = int(order)
    if order_int < 2 or order_int > 8:
        raise HTTPException(
            status_code=422,
            detail=f"stages[{stage_index}].order must be in [2, 8]",
        )
    return order_int


def canonicalize_preprocess_stages(raw_stages: list[dict[str, Any]]) -> list[dict[str, object]]:
    canonical_stages: list[dict[str, object]] = []
    for stage_index, raw_stage in enumerate(raw_stages):
        if not isinstance(raw_stage, dict):
            raise HTTPException(
                status_code=422,
                detail=f"stages[{stage_index}] must be an object",
            )
        stage_type_raw = raw_stage.get("type")
        if not isinstance(stage_type_raw, str) or not stage_type_raw.strip():
            raise HTTPException(
                status_code=422,
                detail=f"stages[{stage_index}].type must be a non-empty string",
            )
        stage_type = stage_type_raw.strip().lower()
        if stage_type == "gain":
            db = _validate_stage_float(raw_stage.get("db"), stage_index=stage_index, field_name="db")
            if abs(db) > CHANNEL_GAIN_DB_LIMIT:
                raise HTTPException(
                    status_code=422,
                    detail=f"stages[{stage_index}].db must be in [-60, 60]",
                )
            canonical_stages.append({"type": "gain", "db": db})
            continue
        if stage_type == "channel_gain":
            raw_gains = raw_stage.get("db_by_channel")
            if not isinstance(raw_gains, list) or not raw_gains:
                raise HTTPException(
                    status_code=422,
                    detail=f"stages[{stage_index}].db_by_channel must be a non-empty list",
                )
            gains = [
                _validate_stage_float(value, stage_index=stage_index, field_name="db_by_channel")
                for value in raw_gains
            ]
            if any(abs(value) > CHANNEL_GAIN_DB_LIMIT for value in gains):
                raise HTTPException(
                    status_code=422,
                    detail=f"stages[{stage_index}].db_by_channel values must be in [-60, 60]",
                )
            canonical_stages.append({"type": "channel_gain", "db_by_channel": gains})
            continue
        if stage_type in {"highpass", "lowpass"}:
            cutoff_hz = _validate_stage_float(
                raw_stage.get("cutoff_hz"),
                stage_index=stage_index,
                field_name="cutoff_hz",
            )
            if cutoff_hz <= 0.0:
                raise HTTPException(
                    status_code=422,
                    detail=f"stages[{stage_index}].cutoff_hz must be > 0",
                )
            canonical_stages.append(
                {
                    "type": stage_type,
                    "cutoff_hz": cutoff_hz,
                    "order": _validate_stage_order(raw_stage.get("order"), stage_index=stage_index),
                }
            )
            continue
        if stage_type == "bandpass":
            low_hz = _validate_stage_float(raw_stage.get("low_hz"), stage_index=stage_index, field_name="low_hz")
            high_hz = _validate_stage_float(raw_stage.get("high_hz"), stage_index=stage_index, field_name="high_hz")
            if low_hz <= 0.0:
                raise HTTPException(
                    status_code=422,
                    detail=f"stages[{stage_index}].low_hz must be > 0",
                )
            if high_hz <= low_hz:
                raise HTTPException(
                    status_code=422,
                    detail=f"stages[{stage_index}].high_hz must be > low_hz",
                )
            canonical_stages.append(
                {
                    "type": "bandpass",
                    "low_hz": low_hz,
                    "high_hz": high_hz,
                    "order": _validate_stage_order(raw_stage.get("order"), stage_index=stage_index),
                }
            )
            continue
        if stage_type in {"dc_block", "passthrough"}:
            canonical_stages.append({"type": stage_type})
            continue
        raise HTTPException(
            status_code=422,
            detail=(
                f"stages[{stage_index}].type must be one of: gain, channel_gain, highpass, lowpass, "
                "bandpass, dc_block, passthrough"
            ),
        )
    return canonical_stages



def _require_finite_hz(name: str, value: float) -> float:
    if not np.isfinite(value) or value < 0.0:
        raise HTTPException(status_code=422, detail=f"{name} must be finite and >= 0")
    return float(value)


def _validated_patch_fields(body: NodeAudioOverride) -> dict[str, Any]:
    """The flat fields this PATCH sets, validated; absent fields are omitted."""
    if body.smoothing is not None and body.smoothing not in _SUPPORTED_SMOOTHING_VALUES:
        raise HTTPException(
            status_code=422,
            detail=f"smoothing {body.smoothing!r} is not implemented by the ingest DSP chain; only 'off' is accepted",
        )
    fields: dict[str, Any] = {}
    channel_gains_db = body.channel_gains_db if body.channel_gains_db is not None else body.mic_gains_db
    if channel_gains_db is not None:
        if not channel_gains_db:
            # Stored, it would build no chain, and every frame of the node would be refused.
            raise HTTPException(status_code=422, detail="channel gains must not be empty")
        if any(not np.isfinite(db) or abs(db) > CHANNEL_GAIN_DB_LIMIT for db in channel_gains_db):
            raise HTTPException(status_code=422, detail="channel gain values must be in [-60, 60] dB")
        fields["mic_gains_db"] = [float(db) for db in channel_gains_db]
    if body.hp_hz is not None:
        fields["hp_hz"] = _require_finite_hz("hp_hz", body.hp_hz)
    if body.lp_hz is not None:
        fields["lp_hz"] = _require_finite_hz("lp_hz", body.lp_hz)
    return fields


def _override_from_flat_fields(flat: dict[str, Any]) -> dict[str, object]:
    """Legacy flat fields -> stored override; channel gains also expand to stages."""
    override: dict[str, object] = {}
    gains = flat.get("mic_gains_db")
    if gains is not None:
        override["mic_gains_db"] = list(gains)
        override["channel_gains_db"] = list(gains)
    for key in ("hp_hz", "lp_hz"):
        if key in flat:
            override[key] = flat[key]
    if gains is not None:
        stages: list[dict[str, object]] = [{"type": "channel_gain", "db_by_channel": list(gains)}]
        for key, stage_type in (("hp_hz", "highpass"), ("lp_hz", "lowpass")):
            if float(flat.get(key, 0.0)) > 0.0:
                stages.append({"type": stage_type, "cutoff_hz": float(flat[key]), "order": LEGACY_FILTER_ORDER})
        override["stages"] = stages
    return override


def _replace_stage(stages: list[dict[str, Any]], stage_type: str, replacement: dict[str, Any] | None) -> None:
    """Swap every ``stage_type`` stage for ``replacement`` (None removes) in place,
    keeping the chain position of the first one; append when there was none."""
    positions = [index for index, stage in enumerate(stages) if stage.get("type") == stage_type]
    for index in reversed(positions):
        del stages[index]
    if replacement is not None:
        stages.insert(positions[0] if positions else len(stages), replacement)


def _apply_fields_to_explicit_stages(stages: list[dict[str, Any]], fields: dict[str, Any]) -> list[dict[str, Any]]:
    edited = [dict(stage) for stage in stages]
    if "mic_gains_db" in fields:
        gain_stage = {"type": "channel_gain", "db_by_channel": list(fields["mic_gains_db"])}
        if any(stage.get("type") == "channel_gain" for stage in edited):
            _replace_stage(edited, "channel_gain", gain_stage)
        else:
            edited.insert(0, gain_stage)
    for key, stage_type in (("hp_hz", "highpass"), ("lp_hz", "lowpass")):
        if key in fields:
            cutoff_hz = float(fields[key])
            replacement = (
                {"type": stage_type, "cutoff_hz": cutoff_hz, "order": LEGACY_FILTER_ORDER} if cutoff_hz > 0.0 else None
            )
            _replace_stage(edited, stage_type, replacement)
    return edited


def merge_node_audio_override(body: NodeAudioOverride, existing_override: dict[str, Any] | None) -> dict[str, object]:
    """Resolve the stored override after applying ``body`` to ``existing_override``.

    Raises ``HTTPException(422)`` on invalid input. An empty result means
    "no override" (the node falls back to the global chain).
    """
    fields = _validated_patch_fields(body)
    if body.stages is not None:
        canonical_stages = canonicalize_preprocess_stages(body.stages)
        if canonical_stages:
            return {"stages": canonical_stages}
        # An empty chain clears the explicit stages; only this PATCH's flat
        # fields remain.
        return _override_from_flat_fields(fields)

    existing = dict(existing_override or {})
    existing_flat = {key: existing[key] for key in _LEGACY_FLAT_KEYS if key in existing}
    if "channel_gains_db" in existing_flat and "mic_gains_db" not in existing_flat:
        existing_flat["mic_gains_db"] = existing_flat["channel_gains_db"]
    existing_flat.pop("channel_gains_db", None)
    existing_stages = existing.get("stages")
    derived_stages = _override_from_flat_fields(existing_flat).get("stages")
    has_explicit_stages = isinstance(existing_stages, list) and bool(existing_stages) and existing_stages != derived_stages
    if has_explicit_stages:
        # Keep the operator's chain (bandpass, dc_block, ...) and edit only the
        # stages the flat fields map to.
        merged: dict[str, object] = {"stages": _apply_fields_to_explicit_stages(existing_stages, fields)}
        # Flat copies keep the pipeline view's per-mic hp/lp/gain readout honest.
        merged.update(existing_flat)
        merged.update(fields)
        if "mic_gains_db" in merged:
            merged["channel_gains_db"] = merged["mic_gains_db"]
        return merged
    return _override_from_flat_fields({**existing_flat, **fields})


def node_audio_override_request_body(body: NodeAudioOverride) -> dict[str, Any]:
    """Re-serialise a PATCH body for the ingest worker (``channel_gains_db`` is
    excluded from ``model_dump`` by the model, so it is added back)."""
    payload = body.model_dump(mode="json", exclude_none=True)
    if body.channel_gains_db is not None:
        payload["channel_gains_db"] = list(body.channel_gains_db)
    return payload


def persist_node_audio_overrides(settings: Settings) -> None:
    """Write the full per-node map into the config overrides file (read at startup)."""
    persisted = load_overrides(settings.config_overrides_path)
    if settings.node_audio_overrides:
        persisted[NODE_AUDIO_OVERRIDES_SETTING_KEY] = {
            node_id: dict(override) for node_id, override in settings.node_audio_overrides.items()
        }
    else:
        persisted.pop(NODE_AUDIO_OVERRIDES_SETTING_KEY, None)
    save_overrides(settings.config_overrides_path, persisted)


class NodeAudioOverrideLocks:
    """One asyncio.Lock per node id, held across merge -> proxy -> store -> persist.

    The merge reads the stored override and the store happens after awaits
    (worker proxy, sidecar forward); without the lock two concurrent PATCHes on
    one node each merge against the same old value and one update is lost.
    Locks are rebuilt when the running loop changes (a new app lifespan).
    """

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._locks: dict[str, asyncio.Lock] = {}

    def for_node(self, node_id: str) -> asyncio.Lock:
        running_loop = asyncio.get_running_loop()
        if running_loop is not self._loop:
            self._loop = running_loop
            self._locks = {}
        return self._locks.setdefault(node_id, asyncio.Lock())


NODE_AUDIO_OVERRIDE_LOCKS = NodeAudioOverrideLocks()
