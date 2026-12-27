"""Pipeline Flow DAG builder — read-only structural + status graph.

Turns the running configuration (Settings, registered nodes, classifier
routing, rules) plus live status (FusionMetrics / sidecar DSP status) into a
:class:`PipelineGraph` for the ``/settings/pipeline`` view.

Every new pipeline stage or routing concept MUST be registered here and in
``config_groups.py``; ``tests/test_config_structured.py`` enforces config-key
coverage so the DAG and the Settings surface cannot silently drift apart.

Design constraints:
  * Pure/dependency-injected — no ``request.app.state`` access here. The
    endpoint gathers inputs and hands them in.
  * Read-only over ``FusionMetrics`` (a ``@dataclass(slots=True)`` — do not add
    fields to it).
  * ``fusion_status=None`` / sidecar unreachable → ``fusion_available=False``,
    health ``"unknown"``, still a valid 200 graph.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

from ..classifiers.routing import (
    CONTEXT_CONTINUOUS_CLIP,
    CONTEXT_DETECTION_TRIGGER,
    CONTEXT_LOCALIZED_RENDER,
    CONTEXT_OMNI_CONTINUOUS,
    RoutingConfig,
)
from ..classifiers.birdnet_threshold_set import BIRDNET_V3_MODEL_VERSION
from ..config import Settings, TrackingConfig
from ..core.config_groups import EXPOSED_CONFIG_KEYS
from ..core.recording_objects_pipeline_nodes import add_recording_objects_pipeline_nodes
from ..core.pipeline_graph_detection_funnel import detection_funnel_for_graph, detection_funnel_status_metrics
from ..core.rule_localization_choice import localization_choice_summary
from ..core.rules import RuleDef
from ..core.tracking_mode_config import TrackingMode, TrackingModeConfig
from ..models import (
    NodeCapability,
    NodeSpec,
    PipelineGraph,
    PipelineGraphColumn,
    PipelineGraphEdge,
    PipelineGraphLane,
    PipelineGraphNode,
    PipelineParam,
    PipelineStageKind,
    PipelineStageStatus,
)

# Column vocabulary — shared with config_groups.py stage ids.
COLUMNS: tuple[tuple[str, str, int], ...] = (
    ("sources", "Sources", 0),
    ("preprocess", "Preprocess", 1),
    ("gates", "Gates", 2),
    ("localize", "Localization", 3),
    ("beamform", "Beamform", 4),
    ("classify", "Classifiers", 5),
    ("track", "Tracking", 6),
    ("alert", "Rules & Alerts", 7),
)

_HealthT = str  # "ok" | "warn" | "danger" | "idle" | "off" | "unknown"

# Post-classification noise-floor texture gate (see ClassificationOrchestrator).
TEXTURE_GATE_NODE_ID = "cls:texture_gate"
# Pre-classification admission ordering (see core/classification_priority.py).
PRIORITY_QUEUE_NODE_ID = "cls:priority_queue"


def _fmt(value: Any, *, suffix: str = "", digits: int | None = None) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        if digits is not None:
            return f"{value:.{digits}f}{suffix}"
        text = f"{value:g}"
        return f"{text}{suffix}"
    return f"{value}{suffix}"


def _param(label: str, value: Any, config_key: str | None = None, **kw: Any) -> PipelineParam:
    # Only keep config_key if it is actually exposed by the flat config API, so
    # deep links never point at a non-existent key (enforced by tests).
    if config_key is not None and config_key not in EXPOSED_CONFIG_KEYS:
        config_key = None
    return PipelineParam(label=label, value=_fmt(value, **kw), config_key=config_key)


def _metrics(fusion_status: dict | None) -> dict[str, Any]:
    if not isinstance(fusion_status, dict):
        return {}
    m = fusion_status.get("metrics")
    return m if isinstance(m, dict) else {}


def _queues(fusion_status: dict | None) -> dict[str, Any]:
    """Queue depths live beside ``metrics`` in the fusion status, not inside it."""
    if not isinstance(fusion_status, dict):
        return {}
    q = fusion_status.get("queue")
    return q if isinstance(q, dict) else {}


def _capabilities(node: NodeSpec) -> set[str]:
    return {c.value if isinstance(c, NodeCapability) else str(c) for c in (node.capabilities or [])}


def build_pipeline_graph(
    *,
    settings: Settings,
    nodes: Iterable[NodeSpec],
    routing: RoutingConfig,
    rules: Iterable[RuleDef],
    fusion_status: dict | None,
    sidecar_dsp_status: dict | None,
    active_pipeline: str,
    now_ns: int,
) -> PipelineGraph:
    nodes = list(nodes)
    rules = list(rules)
    fusion_available = fusion_status is not None
    metrics = _metrics(fusion_status)
    queues = _queues(fusion_status)
    unknown_health: _HealthT = "unknown" if not fusion_available else "ok"

    graph_nodes: list[PipelineGraphNode] = []
    graph_edges: list[PipelineGraphEdge] = []
    lanes: list[PipelineGraphLane] = []
    columns = [PipelineGraphColumn(id=i, title=t, order=o) for (i, t, o) in COLUMNS]

    def add_node(**kw: Any) -> PipelineGraphNode:
        n = PipelineGraphNode(**kw)
        graph_nodes.append(n)
        return n

    def add_edge(
        source: str,
        target: str,
        *,
        kind: str = "audio",
        label: str = "",
        active: bool = True,
        edge_id: str | None = None,
    ) -> None:
        graph_edges.append(
            PipelineGraphEdge(
                # Context routes can deliberately connect the same pair of
                # cards more than once. Their routing identity must survive
                # even though they share endpoints.
                id=edge_id or f"{source}->{target}",
                source=source,
                target=target,
                kind=kind,
                label=label,
                active=active,
            )
        )

    # ── Site lane header ────────────────────────────────────────────────────
    lanes.append(PipelineGraphLane(id="site", title="Site (cross-node)", node_type=None, health=None, link=None, order=0))

    audio_node_ids: list[str] = []
    gate_ids: list[str] = []
    doa_ids: list[str] = []
    ble_present = False

    # ── Per audio-node lanes ────────────────────────────────────────────────
    for order, node in enumerate(sorted(nodes, key=lambda n: n.id), start=1):
        caps = _capabilities(node)
        node_id = node.id
        node_type = node.node_type.value if hasattr(node.node_type, "value") else str(node.node_type)
        has_audio = "audio" in caps or not caps  # legacy nodes without caps assumed audio
        lane_link = f"/settings/nodes/{node_id}"
        lanes.append(
            PipelineGraphLane(
                id=node_id,
                title=node_id,
                node_type=node_type,
                health=None,
                link=lane_link,
                order=order,
            )
        )

        if has_audio:
            audio_node_ids.append(node_id)
            mic_count = max(1, len(node.sensor_offsets_m))
            overrides: dict = settings.node_audio_overrides.get(node_id) or {}

            # Source
            src_id = f"src:{node_id}:audio"
            add_node(
                id=src_id,
                stage=PipelineStageKind.SOURCE,
                column="sources",
                lane=node_id,
                title=node_id,
                subtitle=f"{node_type} · {mic_count} mic{'s' if mic_count != 1 else ''}",
                modality="audio",
                enabled=True,
                node_type=node_type,
                params=[
                    _param("Mics", mic_count),
                    _param("Type", node_type),
                    *_settings_params(settings, _FRONT_END_FIDELITY_SOURCE_PARAM_SPECS),
                    *_settings_params(settings, _NODE_OVERRIDE_SYNC_SOURCE_PARAM_SPECS),
                ],
                status=_node_audio_status(node_id, sidecar_dsp_status, fusion_available),
                link=lane_link,
            )

            # Preprocess
            pre_id = f"pre:{node_id}"
            if overrides.get("stages"):
                pre_params = [_param("Stages", len(overrides["stages"]))]
                for i, st in enumerate(overrides["stages"]):
                    if isinstance(st, dict):
                        pre_params.append(_param(f"[{i}] {st.get('type', '?')}", _stage_summary(st)))
            else:
                pre_params = [
                    _param("Gain ×", float(settings.ingest_gain_multiplier), "ingest_gain_multiplier"),
                    _param("Highpass", float(overrides.get("hp_hz", settings.audio_highpass_hz)), "audio_highpass_hz", suffix=" Hz"),
                    _param("Lowpass", float(overrides.get("lp_hz", settings.audio_lowpass_hz)), "audio_lowpass_hz", suffix=" Hz"),
                ]
            add_node(
                id=pre_id,
                stage=PipelineStageKind.PREPROCESS,
                column="preprocess",
                lane=node_id,
                title="Preprocess",
                subtitle="per-node override" if overrides else "global",
                modality="audio",
                enabled=bool(settings.preprocess_enabled),
                node_type=node_type,
                params=pre_params,
                status=_node_audio_status(node_id, sidecar_dsp_status, fusion_available),
                link=lane_link,
            )
            add_edge(src_id, pre_id, kind="audio")

            # Gate
            gate_id = f"gate:{node_id}"
            omni_min_rms = routing.context(CONTEXT_OMNI_CONTINUOUS).min_rms
            gate_params = [_param("Trigger RMS", float(settings.trigger_rms), "trigger_rms")]
            # --- Field Mode W3-attribution --- noise-floor-relative trigger (OR'd with the RMS gate)
            if settings.trigger_noise_floor_relative_enabled:
                gate_params.append(
                    _param(
                        "Relative trigger",
                        float(settings.trigger_noise_floor_relative_snr_db),
                        "trigger_noise_floor_relative_snr_db",
                        suffix=" dB over floor",
                    )
                )
                gate_params.append(
                    _param(
                        "Fluctuation allowance",
                        float(settings.trigger_noise_floor_fluctuation_multiplier),
                        "trigger_noise_floor_fluctuation_multiplier",
                        suffix=" x mean excess",
                    )
                )
                if settings.trigger_noise_floor_median_channel_level_enabled:
                    gate_params.append(
                        _param("Relative level", "median channel", "trigger_noise_floor_median_channel_level_enabled")
                    )
                if settings.trigger_short_block_excess_enabled:
                    gate_params.append(
                        _param(
                            "Short-block excess",
                            float(settings.trigger_short_block_seconds),
                            "trigger_short_block_seconds",
                            suffix=" s blocks",
                        )
                    )
            if settings.trigger_cross_channel_similarity_enabled:
                gate_params.append(_param("Same sound on every mic", "required", "trigger_cross_channel_similarity_enabled"))
            # --- end Field Mode W3-attribution ---
            if omni_min_rms is not None:
                gate_params.append(_param("Omni min RMS", float(omni_min_rms)))
            if settings.omni_scan_clearest_channel_gate_enabled:
                gate_params.append(_param("Omni gate channel", "clearest", "omni_scan_clearest_channel_gate_enabled"))
            gate_params.extend(_settings_params(settings, _WAVE2_GATE_PARAM_SPECS))
            gate_params.extend(_settings_params(settings, _LOCALIZATION_OVERHAUL_GATE_PARAM_SPECS))
            gate_params.extend(_settings_params(settings, _DETECTOR_FAMILY_GATE_PARAM_SPECS))
            add_node(
                id=gate_id,
                stage=PipelineStageKind.GATE,
                column="gates",
                lane=node_id,
                title="RMS Gate",
                subtitle="trigger / omni",
                modality="audio",
                enabled=True,
                node_type=node_type,
                params=gate_params,
                status=PipelineStageStatus(health=unknown_health, summary=""),
                link=lane_link,
            )
            add_edge(pre_id, gate_id, kind="audio")
            gate_ids.append(gate_id)

            # Per-node DOA (only with array_localization capability)
            if NodeCapability.ARRAY_LOCALIZATION.value in caps:
                doa_id = f"doa:{node_id}"
                add_node(
                    id=doa_id,
                    stage=PipelineStageKind.LOCALIZATION,
                    column="localize",
                    lane=node_id,
                    title="Array DOA",
                    subtitle="per-node bearing",
                    modality="audio",
                    enabled=True,
                    node_type=node_type,
                    params=[_param("Algorithm", settings.localization_algorithm, "localization_algorithm")],
                    status=PipelineStageStatus(health=unknown_health),
                    link=lane_link,
                )
                add_edge(gate_id, doa_id, kind="audio", label="frames")
                doa_ids.append(doa_id)

        # Stub sources per capability.
        if NodeCapability.BLE_RSSI.value in caps:
            ble_present = True
            ble_id = f"src:{node_id}:ble"
            add_node(
                id=ble_id, stage=PipelineStageKind.SOURCE, column="sources", lane=node_id,
                title=f"{node_id} BLE", subtitle="RSSI beacons", modality="ble",
                enabled=True, node_type=node_type,
                params=[_param("Capability", "ble_rssi")],
                status=PipelineStageStatus(health="idle" if fusion_available else "unknown"),
                link=lane_link,
            )
            add_edge(ble_id, "ble:site:tracking", kind="metadata", label="RSSI")
        if NodeCapability.PTZ_CAMERA.value in caps:
            ptz_id = f"src:{node_id}:ptz"
            add_node(
                id=ptz_id, stage=PipelineStageKind.SOURCE, column="sources", lane=node_id,
                title=f"{node_id} PTZ", subtitle="video / effector", modality="video",
                enabled=True, node_type=node_type,
                params=[
                    _param("Capability", "ptz_camera"),
                    _param(
                        "Snapshot retention",
                        int(settings.retention_effector_snapshot_seconds),
                        "retention_effector_snapshot_seconds",
                        suffix=" s",
                    ),
                ],
                status=PipelineStageStatus(health="idle" if fusion_available else "unknown"),
                link=lane_link,
            )
        if NodeCapability.ENVIRONMENT.value in caps or NodeCapability.TEMPERATURE.value in caps:
            env_id = f"src:{node_id}:env"
            add_node(
                id=env_id, stage=PipelineStageKind.SOURCE, column="sources", lane=node_id,
                title=f"{node_id} Env", subtitle="temperature / humidity", modality="environment",
                enabled=True, node_type=node_type,
                params=[_param("Default temp", float(settings.default_temperature_c), "default_temperature_c", suffix=" °C")],
                status=PipelineStageStatus(health="idle" if fusion_available else "unknown"),
                link=lane_link,
            )
            add_edge(env_id, "loc:site:solve", kind="metadata", label="speed of sound")

    # ── Site: cross-node TDOA ───────────────────────────────────────────────
    tdoa_enabled = bool(settings.localization_cross_node_tdoa_enabled)
    if tdoa_enabled:
        tdoa_id = "loc:site:tdoa"
        add_node(
            id=tdoa_id,
            stage=PipelineStageKind.LOCALIZATION,
            column="localize",
            lane="site",
            title="Cross-node TDOA",
            subtitle="pairwise arrivals",
            modality="audio",
            enabled=True,
            params=[
                _param("Clock margin", float(settings.localization_cross_node_clock_margin_sigma), "localization_cross_node_clock_margin_sigma", suffix=" sigma"),
                _param("Clock margin cap", float(settings.localization_cross_node_clock_margin_max_seconds), "localization_cross_node_clock_margin_max_seconds", suffix=" s"),
                _param("Band max (0 = Nyquist)", float(settings.localization_cross_node_band_max_hz), "localization_cross_node_band_max_hz", suffix=" Hz"),
                _param("Window taper", float(settings.localization_cross_node_window_taper_fraction), "localization_cross_node_window_taper_fraction"),
                _param("PHAT beta (1 = plain)", float(settings.localization_cross_node_phat_beta), "localization_cross_node_phat_beta"),
            ],
            status=_tdoa_status(metrics, fusion_available),
            link="/settings/config#localization",
        )
        for gate_id in gate_ids:
            add_edge(gate_id, tdoa_id, kind="audio", label="TDOA pairs")

    # ── Site: solve ─────────────────────────────────────────────────────────
    solve_id = "loc:site:solve"
    add_node(
        id=solve_id,
        stage=PipelineStageKind.LOCALIZATION,
        column="localize",
        lane="site",
        title="Localization Solve",
        subtitle=f"{settings.localization_strategy} · {settings.localization_algorithm}",
        modality="audio",
        enabled=True,
        params=[
            _param("Algorithm", settings.localization_algorithm, "localization_algorithm"),
            _param("Strategy", settings.localization_strategy, "localization_strategy"),
            _param("Band min", float(settings.localization_band_min_hz), "localization_band_min_hz", suffix=" Hz"),
            _param(
                "Skip window high-pass if ingest high-passed",
                bool(settings.localization_skip_window_highpass_when_ingest_highpassed),
                "localization_skip_window_highpass_when_ingest_highpassed",
            ),
            _param(
                "Array band max (0 = c/2d per array)",
                float(settings.localization_band_max_hz),
                "localization_band_max_hz",
                suffix=" Hz",
            ),
            _param(
                "Array window taper",
                float(settings.localization_intra_array_window_taper_fraction),
                "localization_intra_array_window_taper_fraction",
            ),
            _param(
                "Array PHAT beta (1 = plain)",
                float(settings.localization_intra_array_phat_beta),
                "localization_intra_array_phat_beta",
            ),
            _param(
                "Inverted-mic lobe ratio",
                float(settings.localization_polarity_check_decisive_lobe_ratio),
                "localization_polarity_check_decisive_lobe_ratio",
            ),
            _param(
                "Inverted-mic min pairs",
                int(settings.localization_polarity_check_min_decisive_pairs),
                "localization_polarity_check_min_decisive_pairs",
            ),
            _param(
                "Inverted-mic pair share",
                float(settings.localization_polarity_check_inverted_fraction),
                "localization_polarity_check_inverted_fraction",
            ),
            _param(
                "Planar half-space (undeclared nodes)",
                settings.localization_planar_half_space,
                "localization_planar_half_space",
            ),
            _param("Min sensors 3D", settings.min_sensors_for_3d, "min_sensors_for_3d"),
            _param("Min sensors 2D", settings.min_sensors_for_2d, "min_sensors_for_2d"),
            _param("Wavelength gating", bool(settings.wavelength_gating_enabled), "wavelength_gating_enabled"),
            _param(
                "Min reportable conf",
                float(settings.localization_min_reportable_confidence),
                "localization_min_reportable_confidence",
            ),
            _param(
                "Max reportable GDOP",
                float(settings.localization_max_reportable_gdop),
                "localization_max_reportable_gdop",
            ),
            # --- coverage race fix ---
            _param(
                "Wait for all streaming nodes",
                bool(settings.localization_coverage_wait_all_streaming_nodes_enabled),
                "localization_coverage_wait_all_streaming_nodes_enabled",
            ),
            _param(
                "Coverage stall budget",
                float(settings.localization_coverage_stall_budget_seconds),
                "localization_coverage_stall_budget_seconds",
                suffix=" s",
            ),
            _param(
                "Coverage wait cap (0 = from geometry)",
                float(settings.localization_coverage_total_cap_seconds),
                "localization_coverage_total_cap_seconds",
                suffix=" s",
            ),
            # Zero-filled spans: pair weight x joint covered fraction, dropped below the floor.
            _param(
                "Pair min covered fraction",
                float(settings.localization_pair_min_covered_fraction),
                "localization_pair_min_covered_fraction",
            ),
            _param(
                "Pair gap dilation",
                float(settings.localization_pair_coverage_gap_dilation_seconds),
                "localization_pair_coverage_gap_dilation_seconds",
                suffix=" s",
            ),
            *_settings_params(settings, _EVENT_SPAN_GEOMETRY_PARAM_SPECS),
            *_settings_params(settings, _COMPACT_ARRAY_COLLAPSE_GUARD_PARAM_SPECS),
            *_settings_params(settings, _LOCALIZATION_OVERHAUL_SOLVE_PARAM_SPECS),
            *_settings_params(settings, _DETECTOR_FAMILY_SOLVE_PARAM_SPECS),
            *_settings_params(settings, _WAVE2_LOCALIZATION_PARAM_SPECS),
            *_settings_params(settings, _FRONT_END_FIDELITY_SOLVE_PARAM_SPECS),
            *_settings_params(settings, _SENSOR_PARTICIPATION_SOLVE_PARAM_SPECS),
            *_settings_params(settings, _HEIGHT_CONSTRAINED_SOLVE_PARAM_SPECS),
        ],
        status=_solve_status_with_detection_funnel(
            _solve_status(metrics, fusion_available),
            fusion_available=fusion_available,
            active_pipeline=active_pipeline,
            fusion_status=fusion_status,
            sidecar_dsp_status=sidecar_dsp_status,
        ),
        link="/settings/config#localization",
    )
    for doa_id in doa_ids:
        add_edge(doa_id, solve_id, kind="audio", label="bearing")
    if tdoa_enabled:
        add_edge("loc:site:tdoa", solve_id, kind="audio", label="TDOA")
    # --- Field Mode W2-onset-srp ---
    onset_id = "loc:site:onset_srp"
    add_node(
        id=onset_id,
        stage=PipelineStageKind.LOCALIZATION,
        column="localize",
        lane="site",
        title="Onset SRP clustering",
        subtitle="per-note frames → SRP peaks → clusters → LM",
        modality="audio",
        enabled=bool(settings.localization_onset_clustering_enabled),
        params=[
            _param("Enabled", bool(settings.localization_onset_clustering_enabled), "localization_onset_clustering_enabled"),
            _param("Frame", float(settings.onset_frame_seconds), "onset_frame_seconds", suffix=" s"),
            _param("Post-trigger span", float(settings.onset_analysis_post_trigger_seconds), "onset_analysis_post_trigger_seconds", suffix=" s"),
            _param("Sub-bands", int(settings.onset_subband_count), "onset_subband_count"),
            _param("Narrowband → envelope", float(settings.onset_narrowband_bandwidth_hz), "onset_narrowband_bandwidth_hz", suffix=" Hz"),
            _param("Cluster radius", float(settings.onset_cluster_radius_m), "onset_cluster_radius_m", suffix=" m"),
            _param("Max clusters", int(settings.onset_cluster_max_count), "onset_cluster_max_count"),
            _param(
                "Compact-array max aperture",
                float(settings.onset_compact_array_max_aperture_m),
                "onset_compact_array_max_aperture_m",
                suffix=" m",
            ),
            # --- Field Mode S-fixes onset ---
            _param("Max intra-node weight share", float(settings.onset_frame_max_intra_node_weight_share), "onset_frame_max_intra_node_weight_share"),
            _param("Node near-field shells", int(settings.onset_srp_node_grid_ring_count), "onset_srp_node_grid_ring_count"),
            _param("Ground/canopy prior", bool(settings.onset_ground_prior_enabled), "onset_ground_prior_enabled"),
            _param("Canopy ceiling", float(settings.onset_source_max_height_above_ground_m), "onset_source_max_height_above_ground_m", suffix=" m"),
            _param("Range profile", bool(settings.onset_range_profile_enabled), "onset_range_profile_enabled"),
            _param("Max range interval ratio", float(settings.onset_range_observable_max_interval_ratio), "onset_range_observable_max_interval_ratio"),
            # --- end Field Mode S-fixes onset ---
            _param("Collinear mirror max aspect", float(settings.localization_collinear_mirror_max_aspect_ratio), "localization_collinear_mirror_max_aspect_ratio"),
        ],
        status=_onset_srp_status(metrics, fusion_available, bool(settings.localization_onset_clustering_enabled)),
        link="/settings/config#localization",
    )
    for gate_id in gate_ids:
        add_edge(gate_id, onset_id, kind="audio", label="onset frames")
    add_edge(onset_id, solve_id, kind="metadata", label="clusters")
    # --- end Field Mode W2-onset-srp ---
    # --- Field Mode W3-attribution ---
    attribution_id = "cls:site:onset_attribution"
    attribution_enabled = bool(settings.onset_attribution_enabled and settings.localization_onset_clustering_enabled)
    add_node(
        id=attribution_id,
        stage=PipelineStageKind.CLASSIFIER,
        column="classify",
        lane="site",
        title="Cluster attribution",
        subtitle="SNR gradient → LOCO rerun → else unlabelled",
        modality="audio",
        enabled=attribution_enabled,
        params=[
            _param("Enabled", bool(settings.onset_attribution_enabled), "onset_attribution_enabled"),
            _param("Dominance margin", float(settings.onset_attribution_dominance_margin_db), "onset_attribution_dominance_margin_db", suffix=" dB"),
            _param("LOCO", bool(settings.onset_attribution_loco_enabled), "onset_attribution_loco_enabled"),
            _param("Reruns / window", int(settings.onset_attribution_loco_max_reruns_per_window), "onset_attribution_loco_max_reruns_per_window"),
            _param("LOCO min confidence", float(settings.onset_attribution_loco_min_confidence), "onset_attribution_loco_min_confidence"),
            _param("Window label reconcile", bool(settings.onset_window_label_reconciliation_enabled), "onset_window_label_reconciliation_enabled"),
            _param("Reconcile timeout", float(settings.onset_window_label_reconciliation_timeout_seconds), "onset_window_label_reconciliation_timeout_seconds", suffix=" s"),
            _param("Max siblings / window", int(settings.onset_sibling_report_max_per_analysis_window), "onset_sibling_report_max_per_analysis_window"),
        ],
        status=_onset_attribution_status(metrics, fusion_available, attribution_enabled),
        link="/settings/config#localization",
    )
    add_edge(onset_id, attribution_id, kind="metadata", label="cluster levels + masks")
    # --- end Field Mode W3-attribution ---

    # ── Site: beamform ──────────────────────────────────────────────────────
    beam_id = "beam:site"
    beam_active = settings.classification_audio_source == "beamformed"
    add_node(
        id=beam_id,
        stage=PipelineStageKind.BEAMFORM,
        column="beamform",
        lane="site",
        title="Beamformer",
        subtitle=settings.beamformer_type,
        modality="audio",
        enabled=beam_active,
        params=[
            _param("Type", settings.beamformer_type, "beamformer_type"),
            _param("Diagonal loading", float(settings.mvdr_diagonal_loading), "mvdr_diagonal_loading"),
            _param(
                "High band: reference mic",
                bool(settings.classifier_render_high_band_reference_mic_enabled),
                "classifier_render_high_band_reference_mic_enabled",
            ),
            *_settings_params(settings, _FRONT_END_FIDELITY_BEAMFORM_PARAM_SPECS),
        ],
        status=(
            _beam_status(metrics, fusion_available)
            if beam_active else PipelineStageStatus(health="off", summary="disabled by classification audio source")
        ),
        link="/settings/config#beamform",
    )
    add_edge(solve_id, beam_id, kind="audio", label="steer")

    # ── Classifiers ─────────────────────────────────────────────────────────
    _add_classifiers(
        routing=routing,
        settings=settings,
        gate_ids=gate_ids,
        beam_id=beam_id,
        add_node=add_node,
        add_edge=add_edge,
        fusion_available=fusion_available,
        metrics=metrics,
        queues=queues,
    )

    # ── Tracking ────────────────────────────────────────────────────────────
    tc: TrackingConfig = settings.tracking_config()
    track_id = "track:site"
    add_node(
        id=track_id,
        stage=PipelineStageKind.TRACKING,
        column="track",
        lane="site",
        title="Tracking",
        subtitle=tc.tracking_filter,
        modality="audio",
        enabled=True,
        params=[
            _param("Filter", tc.tracking_filter, "tracking_filter"),
            _param("Assoc dist", float(tc.association_distance_m), "association_distance_m", suffix=" m"),
            _param(
                "Gate scales with covariance",
                bool(tc.association_gate_scales_with_covariance_enabled),
                "association_gate_scales_with_covariance_enabled",
            ),
            _param("Stale after", float(tc.track_stale_seconds), "track_stale_seconds", suffix=" s"),
            _param(
                "Stale (wildlife)",
                float(tc.track_stale_seconds_wildlife),
                "track_stale_seconds_wildlife",
                suffix=" s",
            ),
            _param(
                "Stale (vehicle)",
                float(tc.track_stale_seconds_vehicle),
                "track_stale_seconds_vehicle",
                suffix=" s",
            ),
            _param(
                "Coast q cap",
                float(tc.kalman_max_coast_process_seconds),
                "kalman_max_coast_process_seconds",
                suffix=" s",
            ),
            _param(
                "Velocity half-life",
                float(tc.kalman_coast_velocity_half_life_seconds),
                "kalman_coast_velocity_half_life_seconds",
                suffix=" s",
            ),
            _param(
                "Category gate",
                bool(tc.association_category_gate_enabled),
                "association_category_gate_enabled",
            ),
            _param(
                "Reacquire dormant",
                bool(tc.dormant_reacquire_enabled),
                "dormant_reacquire_enabled",
            ),
            _param(
                "Reacquire radius",
                float(tc.dormant_reacquire_radius_m),
                "dormant_reacquire_radius_m",
                suffix=" m",
            ),
            *_field_mode_tracker_params(tc, settings),
            *_field_mode_entity_params(settings),  # Field Mode W3-entity
            *_settings_params(settings, _LOCALIZATION_OVERHAUL_TRACKING_PARAM_SPECS),
            *_settings_params(settings, _FAST_TARGET_TRACKING_PARAM_SPECS),  # use-case plan 0B
        ],
        status=_track_status(metrics, fusion_available),
        link="/settings/config#tracking",
    )
    # Classification feeds tracking through the texture gate.
    add_edge(TEXTURE_GATE_NODE_ID, track_id, kind="metadata", label="detection")

    if ble_present:
        ble_track_id = "ble:site:tracking"
        add_node(
            id=ble_track_id,
            stage=PipelineStageKind.TRACKING,
            column="track",
            lane="site",
            title="BLE Tracking",
            subtitle="RSSI trilateration",
            modality="ble",
            enabled=True,
            params=[_param("Filter", settings.ble_tracking_config().tracking_filter)],
            status=PipelineStageStatus(health="idle" if fusion_available else "unknown"),
            link="/settings/config#tracking",
        )
        add_edge(ble_track_id, track_id, kind="metadata", label="ble track")

    # ── Rules / alerts ──────────────────────────────────────────────────────
    rules_id = "rules:site"
    rule_params: list[PipelineParam] = []
    action_kinds: set[str] = set()
    for rule in rules:
        rule_params.append(_param(rule.rule_id, _rule_condition_summary(rule)))
        for action in rule.actions:
            action_kinds.add(action.action_type)
    add_node(
        id=rules_id,
        stage=PipelineStageKind.RULES,
        column="alert",
        lane="site",
        title="Rules",
        subtitle=f"{len(rules)} rule{'s' if len(rules) != 1 else ''}",
        modality="audio",
        enabled=True,
        params=rule_params or [_param("Rules", 0)],
        status=PipelineStageStatus(health="ok" if fusion_available else "unknown"),
        link="/settings/rules",
    )
    add_edge(track_id, rules_id, kind="metadata", label="tracks")
    # Best-effort member → rules edges (fall back to context-level already covered
    # by member→track→rules). Direct member→rules edge for label-matched rules.
    member_ids = [n.id for n in graph_nodes if n.id.startswith("cls:member:")]
    for member_id in member_ids:
        add_edge(member_id, rules_id, kind="metadata", label="", active=True)

    for kind in sorted(action_kinds) or ["alert"]:
        alert_id = f"alert:{kind}"
        add_node(
            id=alert_id,
            stage=PipelineStageKind.ALERT,
            column="alert",
            lane="site",
            title=kind.replace("_", " ").title(),
            subtitle="action",
            modality="audio",
            enabled=True,
            params=[_param("Type", kind)],
            status=PipelineStageStatus(health="ok" if fusion_available else "unknown"),
            link="/settings/rules",
        )
        add_edge(rules_id, alert_id, kind="alert", label=kind)

    if settings.hass_enabled:
        hass_id = "alert:hass_bridge"
        add_node(
            id=hass_id,
            stage=PipelineStageKind.ALERT,
            column="alert",
            lane="site",
            title="Home Assistant",
            subtitle="MQTT bridge",
            modality="audio",
            enabled=True,
            params=[
                _param("Broker", settings.hass_mqtt_host or "unset"),
                _param("Base topic", settings.hass_base_topic),
            ],
            status=PipelineStageStatus(health="ok" if fusion_available else "unknown"),
            link="/settings/integrations",
        )
        add_edge(rules_id, hass_id, kind="alert", label="hass")

    alert_actions_id = "alert:site:requested_actions"
    add_node(
        id=alert_actions_id,
        stage=PipelineStageKind.ALERT,
        column="alert",
        lane="site",
        title="Alert actions",
        subtitle="requested by a person",
        modality="audio",
        enabled=True,
        params=[
            _param(
                "Record retention",
                settings.retention_alert_actions_seconds,
                "retention_alert_actions_seconds",
                suffix=" s",
            )
        ],
        status=PipelineStageStatus(health="idle" if fusion_available else "unknown"),
        link="/settings/config#storage_retention",
    )
    add_edge(rules_id, alert_actions_id, kind="alert", label="on request")

    add_recording_objects_pipeline_nodes(  # recording objects / trajectory / speech contracts
        settings=settings, add_node=add_node, add_edge=add_edge, make_param=_param,
        audio_source_node_ids=[f"src:{node_id}:audio" for node_id in audio_node_ids],
        track_node_id=track_id, classified_node_id=TEXTURE_GATE_NODE_ID, rules_node_id=rules_id,
        fusion_available=fusion_available,
    )
    structure_hash = _structure_hash(columns, lanes, graph_nodes, graph_edges)
    return PipelineGraph(
        generated_ns=now_ns,
        active_pipeline=active_pipeline if active_pipeline in ("python", "rust") else "python",
        structure_hash=structure_hash,
        fusion_available=fusion_available,
        columns=columns,
        lanes=lanes,
        nodes=graph_nodes,
        edges=graph_edges,
    )


# --- geometry-derived event span --- (label, settings key, display suffix)
_EVENT_SPAN_GEOMETRY_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Coverage delivery margin", "localization_coverage_delivery_margin_seconds", " s"),
    ("Same-event clock margin", "localization_event_span_clock_margin_sigma", " sigma"),
    ("Max cross-node lag", "localization_event_span_max_cross_node_lag_seconds", " s"),
    ("Max parked solves per buffer", "localization_coverage_max_pending_per_buffer", ""),
)


# Per-channel solve participation (core/localization_sensor_participation.py):
# which buffered channels join a Python-ingest solve, and so its 2d/full_3d tier.
_SENSOR_PARTICIPATION_SOLVE_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Keep channels over own floor", "localization_sensor_own_floor_gate_enabled", ""),
    ("Channel event SNR", "localization_sensor_event_snr_db", " dB"),
    ("Channel fluctuation allowance", "localization_sensor_noise_fluctuation_multiplier", " x"),
    ("Channel event block", "localization_sensor_event_block_seconds", " s"),
    ("Sibling event anchor radius", "localization_sensor_event_anchor_radius_blocks", " blocks"),
    ("Channel floor rise", "localization_sensor_noise_floor_rise_seconds", " s"),
    ("Channel floor fall", "localization_sensor_noise_floor_fall_seconds", " s"),
    ("Channel floor warm-up", "localization_sensor_noise_floor_warmup_seconds", " s"),
    ("Channel digital-silence RMS", "localization_sensor_noise_floor_minimum_rms", ""),
    ("Clipping level (of full scale)", "localization_sensor_clipping_full_scale_fraction", ""),
    ("Clipped-sample fraction", "localization_sensor_clipping_sample_fraction", ""),
)


# Three point nodes (core/height_constrained_horizontal_solve.py): the published
# source height band and the bounds a horizontal or bearing claim must meet.
_HEIGHT_CONSTRAINED_SOLVE_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("3-node height-constrained solve", "localization_height_constrained_enabled", ""),
    ("Assumed source height min", "localization_height_constrained_source_z_min_m", " m"),
    ("Assumed source height max", "localization_height_constrained_source_z_max_m", " m"),
    ("Max radial sigma (of range)", "localization_height_constrained_max_radial_std_fraction", ""),
    ("Max bearing sigma", "localization_height_constrained_max_bearing_std_deg", " deg"),
)


# --- localization overhaul --- (label, settings key, display suffix)
_LOCALIZATION_OVERHAUL_GATE_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Sidecar relative trigger", "localization_trigger_noise_floor_relative_enabled", ""),
    ("Sidecar trigger over floor", "localization_trigger_noise_floor_relative_db", " dB"),
    ("Sidecar short-block excess", "localization_trigger_short_block_excess_enabled", ""),
    ("Sidecar short block", "localization_trigger_short_block_seconds", " s"),
    ("Sidecar relative level from median channel", "localization_trigger_median_channel_level_enabled", ""),
    ("Sidecar same sound on every mic", "localization_trigger_cross_channel_similarity_enabled", ""),
)
# Compact-array near-field collapse guard (core/far_field_model_selection.py).
_COMPACT_ARRAY_COLLAPSE_GUARD_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Curvature evidence timing floor", "localization_curvature_evidence_timing_floor_seconds", " s"),
    ("Compact-array min near-field range", "localization_compact_array_minimum_near_field_range_apertures", " apertures"),
    ("Multi-node curvature guard", "localization_network_curvature_guard_enabled", ""),
    ("Bearing-cone radial std floor", "localization_cone_radial_std_floor_m", " m"),
    ("Pair delay outlier scale", "localization_tdoa_outlier_scale_seconds", " s"),
    ("Sound speed uncertainty", "localization_sound_speed_uncertainty_fraction", ""),
    ("Sound speed uncertainty, no reading", "localization_assumed_sound_speed_uncertainty_fraction", ""),
    ("Phase-slope refinement max |tau|", "localization_phase_slope_max_tau_seconds", " s"),
    ("SRP grid height above sensors", "localization_search_height_above_sensors_m", " m"),
)
_LOCALIZATION_OVERHAUL_SOLVE_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Max solve sensors", "localization_max_solve_sensors", ""),
    ("Min pair baseline", "localization_min_pair_baseline_m", " m"),
    ("Solver floor over noise", "localization_solver_floor_relative_db", " dB"),
    ("Max timeline residual", "localization_cross_node_max_timeline_residual_seconds", " s"),
    ("Timeline residual window", "localization_timeline_residual_window_frames", " frames"),
    ("Timeline residual percentile", "localization_timeline_residual_percentile", ""),
    ("Residual flag clear ratio", "localization_timeline_residual_over_limit_clear_ratio", ""),
    ("Clock class uncertainty", "localization_clock_class_uncertainty_seconds", ""),
    ("Unknown clock uncertainty", "localization_clock_unknown_uncertainty_seconds", " s"),
    ("Timestamp step threshold", "localization_timestamp_step_threshold_seconds", " s"),
    ("Step recovery holdoff", "localization_timestamp_step_recovery_holdoff_seconds", " s"),
    ("Clock pair weighting", "localization_clock_pair_weighting_enabled", ""),
    ("Step re-anchor", "localization_timeline_step_reanchor_enabled", ""),
    ("Step confirm frames", "localization_timestamp_step_confirm_frames", " frames"),
    ("Late-frame re-anchor after stale", "localization_late_frame_reanchor_stale_seconds", " s"),
    ("Drift slew fraction of limit", "localization_timeline_drift_slew_fraction", ""),
    ("Sensor registry stale", "localization_sensor_registry_stale_seconds", " s"),
    ("Geometry push move threshold", "sidecar_geometry_push_estimate_move_threshold_m", " m"),
    ("Geometry reconcile interval", "sidecar_geometry_reconcile_interval_seconds", " s"),
    ("Duplicate merge max separation", "localized_handoff_duplicate_merge_max_separation_m", " m"),
    ("Omni-audio bearing min conf", "omni_audio_bearing_min_localization_confidence", ""),
)
_LOCALIZATION_OVERHAUL_TRACKING_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Tracking mode by category", "tracking_mode_by_category", ""),
    ("Fix-pair gate", "association_fix_pair_gate_enabled", ""),
    ("Fix-pair gate by category", "association_fix_pair_gate_by_category", ""),
    ("Observation queue max", "position_observation_queue_max_items", ""),
    ("Unclassified track policy", "position_observation_unclassified_track_policy", ""),
    ("Observation solve ledger max", "position_observation_solve_ledger_max_entries", ""),
    ("Observation solve id memory max", "position_observation_solve_id_memory_max_entries", ""),
    ("Held fix max wait", "position_observation_held_fix_max_wait_seconds", " s"),
    ("Hold event solves for covering render", "position_observation_event_solve_hold_enabled", ""),
)
_LOCALIZATION_OVERHAUL_CLASSIFICATION_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Point-network clip", "point_network_clip_classification_enabled", ""),
)
# --- use-case plan 0A --- detector families, event clips, score pooling
_DETECTOR_FAMILY_GATE_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Impulse family", "localization_impulse_family_enabled", ""),
    ("Sustained narrowband family", "localization_sustained_narrowband_family_enabled", ""),
    ("Continuous-source cadence", "localization_continuous_source_cadence_enabled", ""),
    ("Family policy overrides", "localization_detector_family_policies", ""),
)
# --- use-case Wave 4 --- front-end fidelity (core/front_end_fidelity_settings.py)
_FRONT_END_FIDELITY_SOURCE_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Raw frames pcm24le", "raw_audio_frame_pcm24le_enabled", ""),
    ("Reported GPS position fix", "reported_position_fix_enabled", ""),
    ("GPS UERE (HDOP x)", "position_fix_gps_uere_m", " m"),
    ("Stationary std floor", "position_fix_stationary_std_floor_m", " m"),
    ("KDE admission max sigma", "position_fix_kde_admission_max_sigma_m", " m"),
)
# Split-process ingest re-reads operator node overrides, deletes and estimator resets (core/node_override_storage_sync.py).
_NODE_OVERRIDE_SYNC_SOURCE_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Override sync (split ingest)", "node_override_sync_interval_seconds", " s"),
)
_FRONT_END_FIDELITY_SOLVE_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Timeline rate fit", "localization_timeline_rate_fit_enabled", ""),
    ("Measured residual uncertainty", "localization_clock_measured_residual_uncertainty_enabled", ""),
    ("Shared sound speed", "shared_sound_speed_enabled", ""),
)
_FRONT_END_FIDELITY_BEAMFORM_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Render f32le", "classifier_render_f32le_enabled", ""),
)
# --- use-case Wave 2 integration --- omni relative gate (2E), node state reset
_WAVE2_GATE_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Omni shortest clip", "omni_scan_shortest_clip_seconds", " s"),
    ("Omni relative gate", "omni_scan_noise_floor_relative_enabled", ""),
    ("Omni relative bar", "omni_scan_relative_db", " dB"),
    ("Node trigger state reset", "dsp_stream_inactivity_evict_seconds", " s"),
)
# Bearing fusion timing (2F), shown on the localization stage.
_WAVE2_LOCALIZATION_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Bearing fusion", "multi_node_bearing_fusion_enabled", ""),
    ("Bearing cone reaches far-field max", "localization_bearing_cone_far_field_envelope_enabled", ""),
    ("Bearing propagation margin", "multi_node_bearing_propagation_margin_seconds", " s"),
    ("Bearing max propagation window", "multi_node_bearing_maximum_propagation_window_seconds", " s"),
    ("Bearing source speed std", "multi_node_bearing_assumed_source_speed_std_mps", " m/s"),
    ("Bearing max emission spread", "multi_node_bearing_maximum_emission_spread_seconds", " s"),
)
_DETECTOR_FAMILY_SOLVE_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Recent event solves kept", "localization_recent_event_solve_ledger_max_entries", ""),
)
_DETECTOR_FAMILY_CLASSIFICATION_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Event clips", "classifier_event_clip_enabled", ""),
    ("Event clip length", "classifier_event_clip_seconds", " s"),
    ("Event clip pre-onset", "classifier_event_clip_pre_onset_seconds", " s"),
    ("Event clip min interval", "classifier_event_clip_min_interval_seconds", " s"),
    ("Score pooling", "classifier_score_pooling", ""),
    # Use-case plan 3E (core/continuous_classifier_clip_settings.py).
    ("Continuous clips", "classifier_continuous_clip_enabled", ""),
    ("Continuous clip min interval", "classifier_continuous_clip_min_interval_seconds", " s"),
    ("Drone head min winning frames", "drone_head_min_winning_frame_count", ""),
)
# --- use-case plan 0B --- fast-target tracking + live track publishing
# (core/fast_target_tracking_settings.py)
_FAST_TARGET_TRACKING_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Two-point velocity init", "tracking_two_point_velocity_initialization_enabled", ""),
    ("Aerial category", "tracking_aerial_category_enabled", ""),
    ("Stale (aerial)", "track_stale_seconds_aerial", " s"),
    ("Process noise (aerial)", "kalman_process_noise_aerial", ""),
    ("Speed-aware gate", "tracking_speed_aware_association_gate_enabled", ""),
    ("Speed-aware gate scale", "tracking_speed_aware_association_gate_scale", ""),
    ("Live track publishing", "live_track_publishing_enabled", ""),
    ("Provisional tracks visible", "live_track_provisional_tracks_visible_enabled", ""),
    ("Two-point max birth speed", "tracking_two_point_velocity_initialization_max_birth_speed_mps", " m/s"),
    ("Two-point max pairing gap", "tracking_two_point_velocity_initialization_max_pairing_seconds", " s"),
    ("Live publish min interval", "live_track_publish_min_interval_seconds", " s"),
    ("Live track stale after", "live_track_stale_after_seconds", " s"),
    ("Live removal sweep", "live_track_removal_sweep_interval_seconds", " s"),
    ("Live publish queue", "live_track_publish_queue_max_items", ""),
)


def _settings_params(settings, specs: tuple[tuple[str, str, str], ...]) -> list[PipelineParam]:
    params: list[PipelineParam] = []
    for label, setting_key, suffix in specs:
        value = getattr(settings, setting_key)
        if isinstance(value, dict):
            value = json.dumps(value, sort_keys=True, separators=(",", ":"))
        params.append(_param(label, value, setting_key, suffix=suffix))
    return params
# --- end localization overhaul ---


# --- Field Mode W2-tracker ---
def _field_mode_tracker_params(tc, settings) -> list[PipelineParam]:
    """Species log-odds / partial binding switches + stationary_hold knobs.

    Which categories hold station is the "Tracking mode by category" param."""
    stationary_hold_in_use = TrackingModeConfig.from_mapping(tc.tracking_mode_by_category).any_category_uses(
        TrackingMode.STATIONARY_HOLD
    )
    params = [
        _param("Species log-odds", bool(tc.tracking_species_log_odds_enabled), "tracking_species_log_odds_enabled"),
        _param(
            "Partial binding",
            bool(tc.tracking_partial_constraint_binding_enabled),
            "tracking_partial_constraint_binding_enabled",
        ),
    ]
    if stationary_hold_in_use:
        params.append(
            _param(
                "Relocation gate",
                float(tc.tracking_perched_relocation_gate_max_m),
                "tracking_perched_relocation_gate_max_m",
                suffix=" m",
            )
        )
    if tc.tracking_species_log_odds_enabled:
        params.append(
            _param(
                "Display belief",
                float(tc.tracking_species_display_min_belief),
                # W3-birdnet-cutover: the live value comes from the per-version
                # set, so point the editor at the key that actually drives it.
                "birdnet_v3_species_display_min_belief"
                if str(getattr(settings, "birdnet_model_version", "2.4")) == BIRDNET_V3_MODEL_VERSION
                else "tracking_species_display_min_belief",
            )
        )
        # --- Field Mode S-fixes tracking ---
        params.append(
            _param(
                "Species association gate",
                bool(getattr(tc, "tracking_species_association_gate_enabled", True)),
                "tracking_species_association_gate_enabled",
            )
        )
    if stationary_hold_in_use:
        params.append(
            _param(
                "Concurrent-perch guard",
                bool(getattr(tc, "tracking_perched_concurrent_perch_guard_enabled", True)),
                "tracking_perched_concurrent_perch_guard_enabled",
            )
        )
        # --- end Field Mode S-fixes tracking ---
    return params


def _birdnet_two_threshold_params(settings) -> list[PipelineParam]:
    enabled = bool(getattr(settings, "birdnet_two_threshold_enabled", False))
    params = [_param("Two thresholds", enabled, config_key="birdnet_two_threshold_enabled")]
    if enabled:
        params.append(
            _param(
                "Localize-to-track",
                float(settings.birdnet_localize_to_track_min_confidence),
                config_key="birdnet_localize_to_track_min_confidence",
            )
        )
    return params
# --- end Field Mode W2-tracker ---


# --- Field Mode W3-entity ---
def _field_mode_entity_params(settings) -> list[PipelineParam]:
    """Bird-entity reporting (replaces bucketed reporting for its categories) + grace window."""
    enabled = bool(settings.entity_reporting_enabled)
    params = [_param("Bird entities", enabled, "entity_reporting_enabled")]
    if enabled:
        params.extend(
            [
                _param(
                    "Absorption window",
                    float(settings.entity_absorption_window_seconds),
                    "entity_absorption_window_seconds",
                    suffix=" s",
                ),
                _param(
                    "Pinpoint max σ",
                    float(settings.entity_pinpointed_max_horizontal_uncertainty_m),
                    "entity_pinpointed_max_horizontal_uncertainty_m",
                    suffix=" m",
                ),
                _param(
                    "Rules grace",
                    float(settings.entity_notification_grace_seconds),
                    "entity_notification_grace_seconds",
                    suffix=" s",
                ),
                # --- Field Mode S-fixes tracking ---
                _param(
                    "Covariance absorption",
                    bool(settings.entity_absorption_covariance_gate_enabled),
                    "entity_absorption_covariance_gate_enabled",
                ),
                _param(
                    "Fused canonical row",
                    bool(settings.entity_canonical_row_fused_position_enabled),
                    "entity_canonical_row_fused_position_enabled",
                ),
                # --- end Field Mode S-fixes tracking ---
            ]
        )
    return params
# --- end Field Mode W3-entity ---


# ── BirdNET+ V3.0 (Field Mode W1-birdnet-v3) ────────────────────────────────
def _birdnet_version_params(settings) -> list[PipelineParam]:
    version = str(getattr(settings, "birdnet_model_version", "2.4"))
    params = [_param("BirdNET model", version, config_key="birdnet_model_version")]
    if version == "3.0":
        params.append(
            _param(
                "V3 window max",
                float(settings.birdnet_v3_max_window_seconds),
                config_key="birdnet_v3_max_window_seconds",
                suffix=" s",
            )
        )
        params.append(
            _param(
                "V3 species list",
                settings.birdnet_v3_species_list_path or "all",
                config_key="birdnet_v3_species_list_path",
            )
        )
    return params
# ── end BirdNET+ V3.0 ───────────────────────────────────────────────────────


# --- Field Mode W3-birdnet-cutover ---
def _birdnet_cutover_params(settings) -> list[PipelineParam]:
    """Live per-version thresholds (V3 only) and the two-threshold companion check."""
    from minimappr.classifiers.birdnet_threshold_set import (  # noqa: PLC0415
        BIRDNET_V3_MODEL_VERSION,
        birdnet_threshold_set_for,
        two_threshold_missing_companions,
    )

    params: list[PipelineParam] = []
    if str(getattr(settings, "birdnet_model_version", "2.4")) == BIRDNET_V3_MODEL_VERSION:
        thresholds = birdnet_threshold_set_for(settings)
        params.append(
            _param("V3 trigger", thresholds.trigger_min_confidence, config_key="birdnet_v3_trigger_min_confidence")
        )
        if bool(getattr(settings, "birdnet_two_threshold_enabled", False)):
            params.append(
                _param(
                    "V3 localize-to-track",
                    thresholds.localize_to_track_min_confidence,
                    config_key="birdnet_v3_localize_to_track_min_confidence",
                )
            )
        params.append(
            _param(
                "V3 label migration",
                bool(getattr(settings, "birdnet_v3_label_migration_enabled", True)),
                config_key="birdnet_v3_label_migration_enabled",
            )
        )
    missing = two_threshold_missing_companions(settings)
    if missing:
        params.append(_param("Two-threshold warning", "needs " + " + ".join(missing)))
    return params
# --- end Field Mode W3-birdnet-cutover ---


# ── Classifiers helper ──────────────────────────────────────────────────────
def _add_classifiers(*, routing, settings, gate_ids, beam_id, add_node, add_edge, fusion_available, metrics, queues) -> None:
    health = "ok" if fusion_available else "unknown"
    source_label = settings.classification_audio_source

    ctx_order = [CONTEXT_DETECTION_TRIGGER, CONTEXT_LOCALIZED_RENDER, CONTEXT_OMNI_CONTINUOUS, CONTEXT_CONTINUOUS_CLIP]

    # Members (deduped across contexts). The phone-only field_phone context is
    # never executed by the server, so its members get no server cards.
    seen_members: set[str] = set()
    for ctx_name in ctx_order:
        ctx = routing.contexts.get(ctx_name)
        if ctx is None:
            continue
        for member_id in ctx.run:
            if member_id in seen_members:
                continue
            seen_members.add(member_id)
            spec = routing.classifiers.get(member_id)
            member_node_id = f"cls:member:{member_id}"
            params = []
            if spec is not None:
                params = [
                    _param("Backend", spec.backend),
                    _param("Min conf", float(spec.min_confidence)),
                ]
                if spec.model_path:
                    params.append(_param("Model", spec.model_path))
                if spec.preprocess_profile:
                    params.append(_param("Preprocess", spec.preprocess_profile))
                if spec.compact_embedding:
                    params.append(_param("Similarity embedding", True))
                # ── BirdNET+ V3.0 (Field Mode W1-birdnet-v3) ──
                if spec.backend == "birdnet":
                    params.extend(_birdnet_version_params(settings))
                # ── end BirdNET+ V3.0 ──
                # --- Field Mode W2-tracker ---
                if spec.backend == "birdnet":
                    params.extend(_birdnet_two_threshold_params(settings))
                # --- end Field Mode W2-tracker ---
                # --- Field Mode W3-birdnet-cutover ---
                if spec.backend == "birdnet":
                    params.extend(_birdnet_cutover_params(settings))
                # --- end Field Mode W3-birdnet-cutover ---
            add_node(
                id=member_node_id,
                stage=PipelineStageKind.CLASSIFIER,
                column="classify",
                lane="site",
                title=member_id,
                subtitle=spec.backend if spec else "member",
                modality="audio",
                enabled=True,
                params=params,
                status=_classify_lane_status(metrics, fusion_available),
                link="/settings/config#classification",
            )

    # Contexts describe routes rather than processing stages. Showing them as
    # named direct edges keeps a classifier's card singular while retaining
    # the important distinction between trigger, render, and periodic scans.
    for ctx_name in ctx_order:
        ctx = routing.contexts.get(ctx_name)
        if ctx is None:
            continue
        label = ctx_name.replace("_", " ").title()
        for member_id in ctx.run:
            target = f"cls:member:{member_id}"
            if ctx_name == CONTEXT_DETECTION_TRIGGER:
                for gate_id in gate_ids:
                    add_edge(
                        gate_id,
                        target,
                        kind="audio",
                        label=label,
                        edge_id=f"{gate_id}->{target}:detection_trigger",
                    )
            elif ctx_name == CONTEXT_LOCALIZED_RENDER:
                add_edge(
                    beam_id,
                    target,
                    kind="audio",
                    label=label,
                    active=source_label == "beamformed",
                    edge_id=f"{beam_id}->{target}:localized_render",
                )
            elif ctx_name == CONTEXT_OMNI_CONTINUOUS:
                for gate_id in gate_ids:
                    add_edge(
                        gate_id,
                        target,
                        kind="audio",
                        label=label,
                        edge_id=f"{gate_id}->{target}:omni_continuous",
                    )
            elif ctx_name == CONTEXT_CONTINUOUS_CLIP:
                # Plan 3E: short clips cut beside continuous-source cadence solves.
                add_edge(
                    beam_id,
                    target,
                    kind="audio",
                    label=label,
                    active=bool(settings.classifier_continuous_clip_enabled),
                    edge_id=f"{beam_id}->{target}:continuous_clip",
                )

    # Chain edges (embedding).
    for chain in routing.chains:
        parent = f"cls:member:{chain.after}"
        child = f"cls:member:{chain.chain_id}"
        # Ensure chained member node exists even if not in any context.
        if chain.chain_id not in seen_members:
            seen_members.add(chain.chain_id)
            spec = routing.classifiers.get(chain.chain_id)
            add_node(
                id=child,
                stage=PipelineStageKind.CLASSIFIER,
                column="classify",
                lane="site",
                title=chain.chain_id,
                subtitle=(spec.backend if spec else "chain"),
                modality="audio",
                enabled=True,
                params=[_param("Backend", spec.backend) if spec else _param("Chain", chain.chain_id)],
                status=PipelineStageStatus(health=health),
                link="/settings/config#classification",
            )
        add_edge(parent, child, kind="embedding", label=chain.input)

    # Trigger edges (side-effect hooks, e.g. speech → STT capture). The action's
    # target member is materialized if it isn't already present in a context/chain.
    _action_target_member = {"speech_capture": "stt"}
    for trig in routing.triggers:
        parent = f"cls:member:{trig.on}"
        target_member = _action_target_member.get(trig.action)
        if target_member is None:
            continue
        target = f"cls:member:{target_member}"
        if target_member not in seen_members:
            seen_members.add(target_member)
            spec = routing.classifiers.get(target_member)
            add_node(
                id=target,
                stage=PipelineStageKind.CLASSIFIER,
                column="classify",
                lane="site",
                title=target_member,
                subtitle=(spec.backend if spec else "trigger target"),
                modality="audio",
                enabled=True,
                params=[_param("Backend", spec.backend) if spec else _param("Member", target_member)],
                status=PipelineStageStatus(health=health),
                link="/settings/config#classification",
            )
        add_edge(parent, target, kind="trigger", label=trig.action.replace("_", " "))

    # Post-classification noise-floor texture gate. Every member's result funnels
    # through it (ClassificationOrchestrator._build_result), so it is drawn in
    # series between the members and everything downstream.
    gate_enabled = bool(settings.classification_texture_gate_enabled)
    factor = float(settings.classification_texture_gate_confidence_factor)
    add_node(
        id=TEXTURE_GATE_NODE_ID,
        stage=PipelineStageKind.CLASSIFIER,
        column="classify",
        lane="site",
        title="Texture Gate",
        subtitle="annotate only" if factor >= 1.0 else f"demote ×{factor:g}",
        modality="audio",
        enabled=gate_enabled,
        params=[
            _param("Enabled", gate_enabled, "classification_texture_gate_enabled"),
            _param(
                "Contrast <",
                float(settings.classification_texture_gate_contrast_db),
                "classification_texture_gate_contrast_db",
                suffix=" dB",
            ),
            _param(
                "Flatness >",
                float(settings.classification_texture_gate_flatness_min),
                "classification_texture_gate_flatness_min",
            ),
            _param("Confidence ×", factor, "classification_texture_gate_confidence_factor"),
        ],
        status=(
            PipelineStageStatus(health="ok" if fusion_available else "unknown")
            if gate_enabled
            else PipelineStageStatus(health="off", summary="texture gate disabled")
        ),
        link="/settings/config#classification",
    )
    for member_id in sorted(seen_members):
        add_edge(f"cls:member:{member_id}", TEXTURE_GATE_NODE_ID, kind="metadata", label="result")

    # Admission ordering sits *in front of* the members: it decides which queued
    # work reaches them at all when the lane cannot drain.
    priority_enabled = bool(settings.classification_priority_enabled)
    add_node(
        id=PRIORITY_QUEUE_NODE_ID,
        stage=PipelineStageKind.CLASSIFIER,
        column="classify",
        lane="site",
        title="Priority Queue",
        subtitle="significance + recency" if priority_enabled else "FIFO",
        modality="audio",
        enabled=priority_enabled,
        params=[
            _param("Ordering", priority_enabled, "classification_priority_enabled"),
            *_settings_params(settings, _LOCALIZATION_OVERHAUL_CLASSIFICATION_PARAM_SPECS),
            *_settings_params(settings, _DETECTOR_FAMILY_CLASSIFICATION_PARAM_SPECS),
            _param(
                "Track radius",
                float(settings.classification_priority_track_radius_m),
                "classification_priority_track_radius_m",
                suffix=" m",
            ),
            _param(
                "Buckets",
                int(settings.classification_priority_buckets),
                "classification_priority_buckets",
            ),
            _param(
                "w track",
                float(settings.classification_priority_track_weight),
                "classification_priority_track_weight",
            ),
            _param(
                "w confidence",
                float(settings.classification_priority_confidence_weight),
                "classification_priority_confidence_weight",
            ),
            _param(
                "w tier",
                float(settings.classification_priority_tier_weight),
                "classification_priority_tier_weight",
            ),
            _param(
                "w signal",
                float(settings.classification_priority_signal_weight),
                "classification_priority_signal_weight",
            ),
            _param(
                "w corroboration",
                float(settings.classification_priority_corroboration_weight),
                "classification_priority_corroboration_weight",
            ),
        ],
        status=(
            _classify_queue_status(queues, metrics, fusion_available)
            if priority_enabled
            else PipelineStageStatus(health="off", summary="plain FIFO ordering")
        ),
        link="/settings/config#classification",
    )
    for member_id in sorted(seen_members):
        add_edge(PRIORITY_QUEUE_NODE_ID, f"cls:member:{member_id}", kind="audio", label="admit")


# ── Status helpers ──────────────────────────────────────────────────────────
def _node_audio_status(node_id: str, sidecar_dsp_status: dict | None, fusion_available: bool) -> PipelineStageStatus:
    if not fusion_available:
        return PipelineStageStatus(health="unknown")
    return PipelineStageStatus(health="ok")


def _classify_lane_status(metrics: dict, fusion_available: bool) -> PipelineStageStatus:
    """Lane-wide classification throughput + per-item cost, shown on each run
    member. The timing twins were added after the 2026-08-01 live-box review:
    the lane ran 16 minutes behind realtime with no per-item cost metric."""
    if not fusion_available:
        return PipelineStageStatus(health="unknown")
    stage_in = int(metrics.get("classification_stage_in") or 0)
    stage_out = int(metrics.get("classification_stage_out") or 0)
    total_ms = float(metrics.get("classification_stage_total_time_ms") or 0.0)
    max_ms = float(metrics.get("classification_stage_max_time_ms") or 0.0)
    avg_ms = (total_ms / stage_in) if stage_in > 0 else 0.0
    return PipelineStageStatus(
        health="ok",
        summary=f"in {stage_in} → out {stage_out}",
        metrics=[
            _param("Lane in", stage_in),
            _param("Lane out", stage_out),
            _param("Avg ms", round(avg_ms, 1)),
            _param("Max ms", round(max_ms, 1)),
        ],
    )


def _classify_queue_status(queues: dict, metrics: dict, fusion_available: bool) -> PipelineStageStatus:
    """Queue saturation + what admission ordering had to shed to stay bounded."""
    if not fusion_available:
        return PipelineStageStatus(health="unknown")
    depth = int(queues.get("classification_depth") or 0)
    capacity = int(queues.get("classification_max") or 0)
    shed = int(metrics.get("stage_drops_backpressure") or 0)
    saturation = (depth / capacity) if capacity > 0 else 0.0
    health = "danger" if saturation >= 0.9 else ("warn" if saturation >= 0.5 else "ok")
    return PipelineStageStatus(
        health=health,
        summary=f"{depth}/{capacity} queued" if capacity else "queue idle",
        metrics=[
            _param("Depth", depth),
            _param("Capacity", capacity),
            _param("Shed (backpressure)", shed),
        ],
    )


# --- Field Mode W2-onset-srp ---
def _onset_srp_status(metrics: dict, fusion_available: bool, enabled: bool) -> PipelineStageStatus:
    if not enabled:
        return PipelineStageStatus(health="idle", summary="disabled (legacy single-window solve)")
    if not fusion_available:
        return PipelineStageStatus(health="unknown")
    windows = int(metrics.get("onset_clustering_window_count") or 0)
    accepted = int(metrics.get("onset_clustering_accepted_cluster_count") or 0)
    return PipelineStageStatus(
        health="ok",
        summary=(f"{accepted} birds from {windows} windows" if windows else "enabled; no windows yet"),
        metrics=[
            _param("Windows", windows),
            _param("Accepted clusters", accepted),
            _param("Tentative clusters", int(metrics.get("onset_clustering_tentative_cluster_count") or 0)),
            _param("Echo clusters", int(metrics.get("onset_clustering_echo_cluster_count") or 0)),
        ],
    )
# --- end Field Mode W2-onset-srp ---


# --- Field Mode W3-attribution ---
def _onset_attribution_status(metrics: dict, fusion_available: bool, enabled: bool) -> PipelineStageStatus:
    if not enabled:
        return PipelineStageStatus(health="idle", summary="disabled (window label goes to every cluster)")
    if not fusion_available:
        return PipelineStageStatus(health="unknown")
    windows = int(metrics.get("onset_attribution_window_count") or 0)
    reruns = int(metrics.get("onset_attribution_loco_rerun_count") or 0)
    rerun_ms = float(metrics.get("onset_attribution_loco_rerun_total_ms") or 0.0)
    return PipelineStageStatus(
        health="ok",
        summary=(f"{windows} cluster windows, {reruns} LOCO reruns" if windows else "enabled; no windows yet"),
        metrics=[
            _param("Single cluster", int(metrics.get("onset_attribution_single_cluster_count") or 0)),
            _param("SNR gradient", int(metrics.get("onset_attribution_snr_gradient_settled_count") or 0)),
            _param("LOCO settled", int(metrics.get("onset_attribution_loco_settled_count") or 0)),
            _param("Unlabelled", int(metrics.get("onset_attribution_unlabelled_count") or 0)),
            _param("Rerun cap hits", int(metrics.get("onset_attribution_loco_rerun_cap_hit_count") or 0)),
            _param("Mean rerun", round(rerun_ms / reruns, 1) if reruns else 0.0, suffix=" ms"),
            _param("Promoted tentative", int(metrics.get("onset_attribution_promoted_tentative_count") or 0)),
            _param("Window labels dropped", int(metrics.get("onset_window_reconciliation_dropped_label_count") or 0)),
            _param("Window reconcile timeouts", int(metrics.get("onset_window_reconciliation_timeout_count") or 0)),
        ],
    )
# --- end Field Mode W3-attribution ---


def _tdoa_status(metrics: dict, fusion_available: bool) -> PipelineStageStatus:
    if not fusion_available:
        return PipelineStageStatus(health="unknown")
    measured = int(metrics.get("localization_cross_node_pairs_measured_count") or 0)
    return PipelineStageStatus(
        health="ok",
        summary=(f"{measured} pairs measured" if measured else "configured; no pairs measured yet"),
        metrics=[
            _param("Pairs measured", measured),
            _param("Last pair count", int(metrics.get("last_cross_node_pair_count") or 0)),
            _param(
                "Untrusted-clock pairs excluded",
                int(metrics.get("localization_cross_node_pairs_untrusted_clock_excluded_count") or 0),
            ),
            _param(
                "Residual-gated pairs excluded",
                int(metrics.get("localization_cross_node_pairs_residual_gated_excluded_count") or 0),
            ),
        ],
    )


def _solve_status_with_detection_funnel(
    solve_status: PipelineStageStatus,
    *,
    fusion_available: bool,
    active_pipeline: str,
    fusion_status: dict | None,
    sidecar_dsp_status: dict | None,
) -> PipelineStageStatus:
    """Plan 5B funnel totals (trigger → solve → classify → rules) on the solve card."""
    if not fusion_available:
        return solve_status
    funnel_view = detection_funnel_for_graph(
        active_pipeline=active_pipeline,
        fusion_status=fusion_status,
        sidecar_dsp_status=sidecar_dsp_status,
    )
    solve_status.metrics.extend(detection_funnel_status_metrics(funnel_view))
    return solve_status


def _solve_status(metrics: dict, fusion_available: bool) -> PipelineStageStatus:
    if not fusion_available:
        return PipelineStageStatus(health="unknown")
    out = int(metrics.get("localization_stage_out") or 0)
    fails = int(metrics.get("localization_failures") or 0)
    fallback = int(metrics.get("localization_fallback_count") or 0)
    # P8: sensors left out of solves (counted once per solve), e.g. buffered at
    # another rate. The summary reads the recent window, so a mismatch that was
    # fixed stops showing; the total stays as a metric.
    rate_mismatch_reason = "sample_rate_mismatch"
    recent_window_minutes = float(metrics.get("localization_excluded_sensor_recent_window_seconds") or 0.0) / 60.0
    recent_rate_mismatch_exclusions = int(
        (metrics.get("localization_excluded_sensor_recent_counts_by_reason") or {}).get(rate_mismatch_reason) or 0
    )
    total_rate_mismatch_exclusions = int(
        (metrics.get("localization_excluded_sensor_counts_by_reason") or {}).get(rate_mismatch_reason) or 0
    )
    health = "ok" if out > 0 else ("warn" if fails > 0 or recent_rate_mismatch_exclusions > 0 else "ok")
    summary = f"last: {metrics.get('last_localization_algorithm', '?')}" if out else "configured; no solves yet"
    if recent_rate_mismatch_exclusions:
        recently_excluded_sensors = sum(
            1
            for reasons in (metrics.get("localization_excluded_sensor_recent_counts_by_sensor") or {}).values()
            if reasons.get(rate_mismatch_reason)
        )
        summary = (
            f"{summary}; {recently_excluded_sensors} sensor(s) excluded in the last "
            f"{recent_window_minutes:g} min: sample-rate mismatch"
        )
    return PipelineStageStatus(
        health=health,
        summary=summary,
        metrics=[
            _param("Solved", out),
            _param("Failures", fails),
            _param("Fallbacks", fallback),
            _param("Attempted", str(metrics.get("last_attempted_algorithm", "?"))),
            _param(f"Rate-mismatch exclusions ({recent_window_minutes:g} min)", recent_rate_mismatch_exclusions),
            _param("Rate-mismatch exclusions (total)", total_rate_mismatch_exclusions),
        ],
    )


def _beam_status(metrics: dict, fusion_available: bool) -> PipelineStageStatus:
    if not fusion_available:
        return PipelineStageStatus(health="unknown")
    renders = int(metrics.get("beamform_renders") or 0)
    failures = int(metrics.get("beamform_failures") or 0)
    health = "ok" if renders > 0 else ("warn" if failures > 0 else "ok")
    return PipelineStageStatus(
        health=health,
        summary=f"{renders} renders" if renders else "configured; no renders yet",
        metrics=[_param("Renders", renders), _param("Failures", failures)],
    )


def _track_status(metrics: dict, fusion_available: bool) -> PipelineStageStatus:
    if not fusion_available:
        return PipelineStageStatus(health="unknown")
    associations = int(metrics.get("track_multi_node_association_count") or 0)
    active_tracks = int(metrics.get("tracks_multi_node_active") or 0)
    reacquired = int(metrics.get("track_dormant_reacquired_count") or 0)
    return PipelineStageStatus(
        health="ok",
        summary=(f"{active_tracks} active multi-node tracks" if active_tracks else "configured; no active tracks"),
        metrics=[
            _param("Multi-node associations", associations),
            _param("Active multi-node tracks", active_tracks),
            _param("Dormant reacquisitions", reacquired),
        ],
    )


def _stage_summary(stage: dict) -> str:
    t = stage.get("type")
    if t == "gain":
        return _fmt(float(stage.get("db", 0.0)), suffix=" dB")
    if t in ("highpass", "lowpass"):
        return _fmt(float(stage.get("cutoff_hz", stage.get("hz", 0.0))), suffix=" Hz")
    return str(t)


def _rule_condition_summary(rule: RuleDef) -> str:
    c = rule.condition
    parts: list[str] = []
    if c.labels:
        parts.append("labels: " + ",".join(sorted(c.labels)))
    if c.label_categories:
        parts.append("cats: " + ",".join(sorted(c.label_categories)))
    if c.zone_ids:
        parts.append("zones: " + ",".join(sorted(c.zone_ids)))
    if c.reporting_modalities:
        parts.append("position: " + localization_choice_summary(c.reporting_modalities))
    if c.min_confidence is not None:
        parts.append(f"conf≥{c.min_confidence:g}")
    if c.min_candidate_score is not None:
        parts.append(f"candidate score≥{c.min_candidate_score:g}")
    summary = "; ".join(parts) if parts else "any"
    if not rule.enabled:
        summary = f"(disabled) {summary}"
    return summary


def _structure_hash(columns, lanes, nodes, edges) -> str:
    """sha1 of structural fields only (excludes live status), so the frontend
    can skip re-layout when only status changes across polls."""
    payload = {
        "columns": [(c.id, c.order) for c in columns],
        "lanes": [(l.id, l.order, l.node_type) for l in lanes],
        "nodes": [
            (n.id, n.stage.value, n.column, n.lane, n.enabled, n.node_type,
             [(p.label, p.value, p.config_key) for p in n.params], n.title, n.subtitle)
            for n in nodes
        ],
        "edges": [(e.id, e.source, e.target, e.kind, e.label, e.active) for e in edges],
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()
