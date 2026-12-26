"""One registry for every Settings key the recording-objects / speech / evidence-clip contracts own.

The shared hot files each reference this module with a single line:

* ``config.py``: ``kwargs.update(recording_objects_settings_from_env())`` in
  ``from_env`` and ``recording_objects_setting_errors(self)`` in validation;
* ``main.py``: ``**recording_objects_flat_config_entries(settings)`` in
  ``GET /api/v1/config`` and ``recording_objects_patch_errors`` in PATCH;
* ``settings_store.py``: ``CONFIG_PATCH_ALLOWLIST.update(RECORDING_OBJECTS_PATCH_ALLOWLIST)``;
* ``config_groups.py``: ``*RECORDING_OBJECTS_CONFIG_GROUPS``.

A contract adds a key by appending a ``SettingSpec`` to its own module and the
matching field to ``Settings``; nothing else in the hot files changes.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from minimappr.core.coyote_candidate_config import (
    COYOTE_CANDIDATE_SETTING_SPECS,
    coyote_candidate_setting_errors,
)
from minimappr.core.evidence_clip_config import EVIDENCE_CLIP_SETTING_SPECS, evidence_clip_setting_errors
from minimappr.core.non_event_audio import NON_EVENT_AUDIO_SETTING_SPECS, non_event_audio_setting_errors
from minimappr.core.object_recording_config import (
    OBJECT_RECORDING_SETTING_SPECS,
    object_recording_setting_errors,
)
from minimappr.core.source_trajectory_config import (
    SOURCE_TRAJECTORY_SETTING_SPECS,
    source_trajectory_setting_errors,
)
from minimappr.core.speech_config import SPEECH_SETTING_SPECS, speech_setting_errors
from minimappr.core.setting_spec import SettingSpec, flat_config_value, settings_values_from_environment

# (group_id, title, keys) — rendered as non-stage groups in /settings/config.
_CONTRACT_GROUPS: tuple[tuple[str, str, tuple[SettingSpec, ...]], ...] = (
    ("object_recording", "Object Recording", OBJECT_RECORDING_SETTING_SPECS),
    ("source_trajectories", "Source Trajectories", SOURCE_TRAJECTORY_SETTING_SPECS),
    ("speech", "Speech & Transcripts", SPEECH_SETTING_SPECS),
    ("evidence_clips", "Evidence Clips", EVIDENCE_CLIP_SETTING_SPECS),
    ("coyote_candidates", "Coyote Candidates", COYOTE_CANDIDATE_SETTING_SPECS),
    ("non_event_audio", "Audio of Non-Events", NON_EVENT_AUDIO_SETTING_SPECS),
)
_CONTRACT_ERROR_FUNCTIONS = (
    object_recording_setting_errors,
    source_trajectory_setting_errors,
    speech_setting_errors,
    evidence_clip_setting_errors,
    coyote_candidate_setting_errors,
    non_event_audio_setting_errors,
)

RECORDING_OBJECTS_SETTING_SPECS: tuple[SettingSpec, ...] = tuple(
    spec for (_group_id, _title, specs) in _CONTRACT_GROUPS for spec in specs
)
RECORDING_OBJECTS_SETTING_KEYS: tuple[str, ...] = tuple(spec.key for spec in RECORDING_OBJECTS_SETTING_SPECS)

# config_groups.CONFIG_STAGE_GROUPS entry shape: (group_id, title, stage_kind | None, keys).
RECORDING_OBJECTS_CONFIG_GROUPS: tuple[tuple[str, str, None, tuple[str, ...]], ...] = tuple(
    (group_id, title, None, tuple(spec.key for spec in specs)) for (group_id, title, specs) in _CONTRACT_GROUPS
)

RECORDING_OBJECTS_PATCH_ALLOWLIST: dict[str, type] = {
    spec.key: spec.patch_coercion_type for spec in RECORDING_OBJECTS_SETTING_SPECS if spec.patchable
}


def recording_objects_settings_from_env() -> dict[str, Any]:
    return settings_values_from_environment(RECORDING_OBJECTS_SETTING_SPECS)


def recording_objects_flat_config_entries(settings) -> dict[str, object]:
    return {key: flat_config_value(getattr(settings, key)) for key in RECORDING_OBJECTS_SETTING_KEYS}


def normalize_recording_objects_setting_types(settings) -> None:
    """Coerce Path-typed keys (env/YAML/PATCH deliver str) in place."""
    for spec in RECORDING_OBJECTS_SETTING_SPECS:
        if spec.value_type is Path:
            setattr(settings, spec.key, Path(getattr(settings, spec.key)))


def recording_objects_setting_errors(values) -> list[str]:
    errors: list[str] = []
    for error_function in _CONTRACT_ERROR_FUNCTIONS:
        errors.extend(error_function(values))
    return errors


def recording_objects_patch_errors(coerced: dict[str, object], settings) -> list[str]:
    """Same validation Settings applies at startup, on the merged (patched over
    current) view, so a persisted override can never fail the next startup."""
    if not any(key in coerced for key in RECORDING_OBJECTS_SETTING_KEYS):
        return []
    merged_view = SimpleNamespace(
        **{key: coerced.get(key, getattr(settings, key)) for key in RECORDING_OBJECTS_SETTING_KEYS}
    )
    return recording_objects_setting_errors(merged_view)


__all__ = [
    "RECORDING_OBJECTS_CONFIG_GROUPS",
    "RECORDING_OBJECTS_PATCH_ALLOWLIST",
    "RECORDING_OBJECTS_SETTING_KEYS",
    "RECORDING_OBJECTS_SETTING_SPECS",
    "normalize_recording_objects_setting_types",
    "recording_objects_flat_config_entries",
    "recording_objects_patch_errors",
    "recording_objects_setting_errors",
    "recording_objects_settings_from_env",
]
