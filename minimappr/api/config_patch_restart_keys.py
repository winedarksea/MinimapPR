"""Which ``PATCH /api/v1/config`` keys need a restart to take effect.

A patched key only takes effect immediately if something re-reads it from
``Settings`` on the hot path. Components that copy Settings into their own
config dataclass at construction (``Settings.tracking_config()``,
``hass_config()``, ``FusionNode.__init__`` ...) never see a later PATCH, and a
PATCH that reports success for those is how a change "does nothing" and then
lands all at once on the next restart.

Instead of hand-listing keys (which drifted: ``hass_*``, ``TrackingConfig``
fields, the texture gate and drone-head keys were all missing), the set is
derived from the construction-time readers themselves:

* each component-config builder is run against a read-recording proxy of a
  default ``Settings``, *and* its source is scanned for ``self.<field>`` /
  ``settings.<field>`` reads (the scan covers branches the default values do
  not take, e.g. ``a and b`` short-circuits);
* ``FusionNode.__init__`` and the classifier factory, which read Settings
  directly rather than through a builder, are scanned statically.

Keys the cleanup pass re-reads on every run stay hot even when a constructor
also snapshots them: cleanup governs actual deletion.
"""

from __future__ import annotations

import ast
import functools
import inspect
import textwrap
from dataclasses import fields as dataclass_fields
from types import ModuleType
from typing import Any, Callable, Iterable

from minimappr.api.config_patch_validation import is_field_mode_tracker_key
from minimappr.api.entity_routes import is_entity_reporting_setting_key
from minimappr.classifiers import factory as classifier_factory_module
from minimappr.classifiers import routing as classifier_routing_module
from minimappr.cleanup_service import builtin_retention_rules, load_cleanup_policy
from minimappr.config import Settings
from minimappr.core.continuous_classifier_clip_settings import CONTINUOUS_CLASSIFIER_CLIP_SETTING_KEYS
from minimappr.core.detector_family_settings import DETECTOR_FAMILY_SETTING_KEYS
from minimappr.core.faint_continuous_detection_settings import (
    FAINT_CONTINUOUS_DETECTION_SETTING_KEYS,
    SIDECAR_FORWARDED_FAINT_CONTINUOUS_DETECTION_SETTING_KEYS,
)
from minimappr.core.fast_target_tracking_settings import FAST_TARGET_TRACKING_SETTING_KEYS
from minimappr.core.front_end_fidelity_settings import (
    FRONT_END_FIDELITY_SETTING_KEYS,
    FRONT_END_FIDELITY_SIDECAR_SETTING_KEYS,
)
from minimappr.core.fusion_node import FusionNode
from minimappr.core.height_constrained_localization_settings import HEIGHT_CONSTRAINED_SETTING_KEYS
from minimappr.core.localization_overhaul_config import RUST_FORWARDED_LOCALIZATION_SETTING_KEYS
from minimappr.core.position_observation_config import position_observation_config_from_settings
from minimappr.core.detection_progress_settings import DETECTION_PROGRESS_SETTING_KEYS
from minimappr.core.sensor_participation_settings import SENSOR_PARTICIPATION_SETTING_KEYS
from minimappr.core.timeline_discipline import TimelineDisciplinePolicy
from minimappr.core.localization_pair_coverage import SIDECAR_FORWARDED_PAIR_COVERAGE_SETTING_KEYS
from minimappr.settings_store import CONFIG_PATCH_ALLOWLIST

SETTINGS_FIELD_NAMES = frozenset(field.name for field in dataclass_fields(Settings))
# Inside Settings methods the receiver is ``self``; elsewhere ``self`` is the
# component, so only ``settings`` / ``self.settings`` count.
_SETTINGS_METHOD_RECEIVERS = frozenset({"self"})
_COMPONENT_SETTINGS_RECEIVERS = frozenset({"settings"})

# Settings builders whose result is handed to a component built once at startup,
# whatever the ingest backend (TrackManager, BLE tracker, HASS bridge,
# federation, effectors, entity coordinator, storage).
ALWAYS_STARTUP_BUILT_CONFIG_BUILDERS: tuple[str, ...] = (
    "tracking_config",
    "ble_tracking_config",
    "entity_reporting_config",
    "hass_config",
    "federation_config",
    "effector_manager_config",
    "storage_config",
)

# Builders consumed only by the Python ingest pipeline (FusionNode and the
# localizer/classifier it is handed).
PYTHON_INGEST_STARTUP_BUILT_CONFIG_BUILDERS: tuple[str, ...] = (
    "localization_config",
    "classifier_config",
    "birdnet_v3_config",
    "fusion_config",
    "omni_scan_noise_floor_gate_config",
    "bearing_fusion_timing_config",
    "onset_srp_clustering_config",
    "onset_cluster_attribution_config",
    "relative_trigger_config",
)

# Free-function builders snapshotted at startup in both backends: FusionNode's
# seam factory builds the position-observation pipeline once, and sidecar
# renders reach the tracker through that same pipeline.
ALWAYS_STARTUP_BUILT_FREE_CONFIG_BUILDERS: tuple[Callable[[Any], Any], ...] = (
    position_observation_config_from_settings,
)

# Python components built once at startup that read keys outside any builder:
# the speech pipeline (FusionNode.__init__), the recording trajectory provider
# and the track trajectory recorder. Turning ``stt_enabled`` off is also
# enforced live per utterance (privacy); turning it on needs the restart.
PYTHON_STARTUP_BUILT_RESTART_REQUIRED_KEYS = frozenset(
    {
        "stt_enabled",
        "speech_vad_scanner_enabled",
        "object_recording_trajectory_source",
        "track_activity_merge_gap_seconds",
    }
)


class _SettingsReadRecorder:
    """Delegates to a real Settings and records every field read.

    Settings methods are re-bound to the recorder so reads made by nested
    builder calls (``ble_tracking_config`` -> ``tracking_config``) are seen too.
    """

    def __init__(self, settings: Settings, read_field_names: set[str]) -> None:
        object.__setattr__(self, "_recorded_settings", settings)
        object.__setattr__(self, "_read_field_names", read_field_names)

    def __getattr__(self, name: str) -> Any:
        if name in SETTINGS_FIELD_NAMES:
            self._read_field_names.add(name)
            return getattr(self._recorded_settings, name)
        class_attribute = getattr(type(self._recorded_settings), name, None)
        if inspect.isfunction(class_attribute):
            return functools.partial(class_attribute, self)
        return getattr(self._recorded_settings, name)


def _is_settings_expression(node: ast.AST, receiver_names: frozenset[str]) -> bool:
    return (isinstance(node, ast.Name) and node.id in receiver_names) or (
        isinstance(node, ast.Attribute) and node.attr == "settings"
    )


def _resolve_called_function(call: ast.Call, module_globals: dict[str, Any]) -> Any:
    """``name(...)`` or ``Name.attr(...)`` resolved against the caller's module."""
    func = call.func
    if isinstance(func, ast.Name):
        return module_globals.get(func.id)
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return getattr(module_globals.get(func.value.id), func.attr, None)
    return None


def _settings_reads_in_source(
    source_object: Callable[..., Any] | ModuleType,
    receiver_names: frozenset[str] = _COMPONENT_SETTINGS_RECEIVERS,
    *,
    follow_settings_calls: bool = False,
) -> set[str]:
    """Settings fields named as ``<receiver>.<field>``, ``self.settings.<field>``
    or ``getattr(<receiver>, "<field>", ...)`` in ``source_object``'s source.

    ``<receiver>.<method>()`` calls on a Settings method are always followed.
    With ``follow_settings_calls``, functions the source hands ``settings`` to
    (``X.from_settings(settings)``, ``build_y(settings, ...)``) are scanned one
    level deep: that is how a constructor captures config through helpers.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(source_object)))
    module = source_object if isinstance(source_object, ModuleType) else inspect.getmodule(source_object)
    module_globals = vars(module) if module is not None else {}
    read_field_names: set[str] = set()
    followed_methods: set[str] = set()
    followed_functions: list[tuple[Any, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _is_settings_expression(node.value, receiver_names):
            if node.attr in SETTINGS_FIELD_NAMES:
                read_field_names.add(node.attr)
            elif inspect.isfunction(getattr(Settings, node.attr, None)):
                followed_methods.add(node.attr)
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in SETTINGS_FIELD_NAMES
            ):
                read_field_names.add(node.args[1].value)
            elif follow_settings_calls:
                called = _resolve_called_function(node, module_globals)
                if not (inspect.isfunction(called) or inspect.ismethod(called)):
                    continue
                for argument_index, argument in enumerate(node.args):
                    if _is_settings_expression(argument, receiver_names):
                        followed_functions.append((called, argument_index))
    for method_name in followed_methods - {getattr(source_object, "__name__", None)}:
        read_field_names |= _settings_reads_in_source(getattr(Settings, method_name), _SETTINGS_METHOD_RECEIVERS)
    for called, argument_index in followed_functions:
        # The helper may name its Settings parameter anything; use the one that
        # receives ``settings`` positionally (bound classmethods drop ``cls``).
        parameter_names = list(inspect.signature(called).parameters)
        if argument_index < len(parameter_names):
            read_field_names |= _settings_reads_in_source(called, frozenset({parameter_names[argument_index]}))
    return read_field_names


def settings_fields_read_by(builder: Callable[[Any], Any]) -> set[str]:
    """Union of the fields a builder reads at runtime (default Settings) and
    the fields its source names on any branch."""
    recorded_field_names: set[str] = set()
    builder(_SettingsReadRecorder(Settings(), recorded_field_names))
    receivers = _SETTINGS_METHOD_RECEIVERS if builder.__qualname__.startswith("Settings.") else _COMPONENT_SETTINGS_RECEIVERS
    return recorded_field_names | _settings_reads_in_source(builder, receivers)


def _settings_builder_reads(builder_names: Iterable[str]) -> set[str]:
    read_field_names: set[str] = set()
    for builder_name in builder_names:
        read_field_names |= settings_fields_read_by(getattr(Settings, builder_name))
    return read_field_names


def _always_startup_built_reads() -> set[str]:
    read_field_names = _settings_builder_reads(ALWAYS_STARTUP_BUILT_CONFIG_BUILDERS)
    for builder in ALWAYS_STARTUP_BUILT_FREE_CONFIG_BUILDERS:
        read_field_names |= settings_fields_read_by(builder)
    return read_field_names


def cleanup_pass_live_setting_keys() -> frozenset[str]:
    """Keys the cleanup pass re-reads on every run (``load_cleanup_policy``)."""
    return frozenset(
        settings_fields_read_by(load_cleanup_policy) | _settings_reads_in_source(builtin_retention_rules)
    )


def _allowlisted(keys: Iterable[str]) -> set[str]:
    return set(CONFIG_PATCH_ALLOWLIST).intersection(keys)


def _domain_owned_python_ingest_restart_keys() -> set[str]:
    """Domain key sets whose readers are startup-built. Each set is owned by its
    domain module; only ``PYTHON_STARTUP_BUILT_RESTART_REQUIRED_KEYS`` is local."""
    keys = _allowlisted(PYTHON_STARTUP_BUILT_RESTART_REQUIRED_KEYS)
    keys |= {key for key in CONFIG_PATCH_ALLOWLIST if is_field_mode_tracker_key(key)}
    keys |= {key for key in CONFIG_PATCH_ALLOWLIST if is_entity_reporting_setting_key(key)}
    keys |= {key for key in CONFIG_PATCH_ALLOWLIST if key == "birdnet_model_version" or key.startswith("birdnet_v3_")}
    keys |= _allowlisted(FAST_TARGET_TRACKING_SETTING_KEYS)
    keys |= _allowlisted(CONTINUOUS_CLASSIFIER_CLIP_SETTING_KEYS)
    keys |= _allowlisted(FRONT_END_FIDELITY_SETTING_KEYS)
    keys |= _allowlisted(SENSOR_PARTICIPATION_SETTING_KEYS)
    keys |= _allowlisted(DETECTION_PROGRESS_SETTING_KEYS)
    keys |= _allowlisted(DETECTOR_FAMILY_SETTING_KEYS)
    keys |= _allowlisted(FAINT_CONTINUOUS_DETECTION_SETTING_KEYS)
    # The omni scanner is built in FusionNode.start(), not __init__.
    keys |= {key for key in CONFIG_PATCH_ALLOWLIST if key.startswith("omni_scan_")}
    return keys


@functools.cache
def python_ingest_restart_required_keys() -> frozenset[str]:
    """Keys the combined/python-ingest process cannot pick up without a restart."""
    keys = _always_startup_built_reads() | _settings_builder_reads(PYTHON_INGEST_STARTUP_BUILT_CONFIG_BUILDERS)
    # FusionNode.__init__ snapshots the retention knobs for the snippet expiry it
    # stamps, but the cleanup pass re-reads them each run and governs deletion,
    # so those stay hot.
    keys |= _settings_reads_in_source(FusionNode.__init__, follow_settings_calls=True) - cleanup_pass_live_setting_keys()
    keys |= settings_fields_read_by(TimelineDisciplinePolicy.from_settings)  # the ingest audio buffers
    # Classifiers (BirdNET pool, YAMNet gain, drone head) are built once at startup.
    keys |= _settings_reads_in_source(classifier_factory_module)
    keys |= _settings_reads_in_source(classifier_routing_module.apply_settings)
    return frozenset(_allowlisted(keys) | _domain_owned_python_ingest_restart_keys())


def _sidecar_spawn_forwarded_keys() -> set[str]:
    """Keys that reach the Rust sidecar (or the classifier helper it spawns)
    only through its spawn environment."""
    keys = {
        "classification_audio_source",
        "classifier_render_high_band_reference_mic_enabled",
        "birdnet_enabled",
        "min_localization_confidence",
        "localization_band_min_hz",
        "localization_band_max_hz",
        "localization_cross_node_band_max_hz",
        "localization_cross_node_window_taper_fraction",
        "localization_intra_array_window_taper_fraction",
        "localization_intra_array_phat_beta",
        "localization_cross_node_phat_beta",
        "localization_window_seconds",
        "birdnet_trigger_min_confidence",
        "birdnet_geo_min_confidence",
        "trigger_rms",
        "trigger_cooldown_seconds",
        "localization_coverage_wait_all_streaming_nodes_enabled",
        "localization_coverage_stall_budget_seconds",
        "localization_coverage_total_cap_seconds",
    }
    keys.update(RUST_FORWARDED_LOCALIZATION_SETTING_KEYS)
    keys.update(SIDECAR_FORWARDED_PAIR_COVERAGE_SETTING_KEYS)
    keys.update(DETECTOR_FAMILY_SETTING_KEYS)
    keys.update(SIDECAR_FORWARDED_FAINT_CONTINUOUS_DETECTION_SETTING_KEYS)
    keys.update(CONTINUOUS_CLASSIFIER_CLIP_SETTING_KEYS)
    keys.update(FRONT_END_FIDELITY_SIDECAR_SETTING_KEYS)
    keys.update(HEIGHT_CONSTRAINED_SETTING_KEYS)
    keys |= {key for key in CONFIG_PATCH_ALLOWLIST if key.startswith("onset_")}
    keys.add("localization_onset_clustering_enabled")
    # The sidecar's Python classifier subprocess reads these once at spawn.
    keys |= {key for key in CONFIG_PATCH_ALLOWLIST if key == "birdnet_model_version" or key.startswith("birdnet_v3_")}
    # Python components that run alongside the sidecar.
    keys |= {key for key in CONFIG_PATCH_ALLOWLIST if is_field_mode_tracker_key(key)}
    keys |= {key for key in CONFIG_PATCH_ALLOWLIST if is_entity_reporting_setting_key(key)}
    keys.update(PYTHON_STARTUP_BUILT_RESTART_REQUIRED_KEYS)
    return keys


@functools.cache
def rust_ingest_restart_required_keys() -> frozenset[str]:
    """Keys a combined process with ``ingest_backend=rust`` needs a restart for:
    sidecar spawn-env keys plus the Python components built in both backends."""
    keys = _sidecar_spawn_forwarded_keys() | _always_startup_built_reads()
    return frozenset(_allowlisted(keys))


def restart_required_patched_keys(patched_keys: Iterable[str], *, ingest_backend: str) -> list[str]:
    # Derived lazily (source parsing, ~0.2 s) so app import does not pay for it.
    restart_keys = (
        rust_ingest_restart_required_keys() if ingest_backend == "rust" else python_ingest_restart_required_keys()
    )
    return sorted(key for key in patched_keys if key in restart_keys)
