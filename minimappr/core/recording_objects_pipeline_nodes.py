"""Pipeline DAG cards for the recording-objects / trajectory / speech contracts.

``build_pipeline_graph`` calls :func:`add_recording_objects_pipeline_nodes`
once, handing in its node/edge/param builders (this module must not import
``pipeline_graph``: that module imports this one). Every param links to its
flat config key so the DAG deep-links into ``/settings/config``.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

from minimappr.models import PipelineStageKind, PipelineStageStatus

OBJECT_RECORDING_NODE_ID = "rec:site:object_render"
TRAJECTORY_RECORDER_NODE_ID = "track:site:trajectory_recorder"
SPEECH_PIPELINE_NODE_ID = "cls:site:speech_pipeline"
ALERT_EVIDENCE_NODE_ID = "alert:site:evidence_clips"
COYOTE_CANDIDATES_NODE_ID = "cls:coyote_candidates"


def _health(fusion_available: bool) -> str:
    return "ok" if fusion_available else "unknown"


def _add_object_recording_node(*, settings, add_node, add_edge, make_param, audio_source_node_ids, fusion_available) -> None:
    recording_config = settings.object_recording_config()
    add_node(
        id=OBJECT_RECORDING_NODE_ID,
        stage=PipelineStageKind.BEAMFORM,
        column="beamform",
        lane="site",
        title="Object Recording",
        subtitle=f"offline · {recording_config.render_backend}",
        modality="audio",
        enabled=True,
        params=[
            make_param(
                "Max duration",
                float(settings.object_recording_max_duration_seconds),
                "object_recording_max_duration_seconds",
                suffix=" s",
            ),
            make_param(
                "Raw write-through",
                bool(settings.object_recording_raw_write_through_enabled),
                "object_recording_raw_write_through_enabled",
            ),
            make_param("Formats", ",".join(recording_config.export_formats), "object_recording_export_formats"),
            make_param("Backend", recording_config.render_backend, "object_render_backend"),
            make_param(
                "Trajectories", recording_config.trajectory_source.value, "object_recording_trajectory_source"
            ),
            make_param("Max nulls", int(settings.object_extraction_max_nulls), "object_extraction_max_nulls"),
            make_param(
                "Diagonal loading",
                float(settings.object_extraction_diagonal_loading),
                "object_extraction_diagonal_loading",
            ),
        ],
        status=PipelineStageStatus(health=_health(fusion_available)),
        link="/settings/config#object_recording",
    )
    for source_node_id in audio_source_node_ids:
        add_edge(source_node_id, OBJECT_RECORDING_NODE_ID, kind="audio", label="raw capture")


def _add_trajectory_recorder_node(*, settings, add_node, add_edge, make_param, track_node_id, fusion_available) -> None:
    trajectory_config = settings.source_trajectory_config()
    add_node(
        id=TRAJECTORY_RECORDER_NODE_ID,
        stage=PipelineStageKind.TRACKING,
        column="track",
        lane="site",
        title="Trajectory Recorder",
        subtitle="applied solves + activity",
        modality="audio",
        enabled=trajectory_config.recording_enabled,
        params=[
            make_param("Enabled", trajectory_config.recording_enabled, "trajectory_recording_enabled"),
            make_param(
                "Flush interval",
                trajectory_config.flush_interval_seconds,
                "trajectory_recording_flush_interval_seconds",
                suffix=" s",
            ),
            make_param("Retention", trajectory_config.retention_seconds, "trajectory_retention_seconds", suffix=" s"),
        ],
        status=PipelineStageStatus(health=_health(fusion_available) if trajectory_config.recording_enabled else "off"),
        link="/settings/config#source_trajectories",
    )
    add_edge(
        track_node_id,
        TRAJECTORY_RECORDER_NODE_ID,
        kind="metadata",
        label="applied solves",
        active=trajectory_config.recording_enabled,
    )
    add_edge(
        TRAJECTORY_RECORDER_NODE_ID,
        OBJECT_RECORDING_NODE_ID,
        kind="metadata",
        label="trajectories",
        active=trajectory_config.recording_enabled,
    )


def _add_speech_pipeline_node(*, settings, add_node, add_edge, make_param, audio_source_node_ids, fusion_available) -> None:
    speech_config = settings.speech_config()
    add_node(
        id=SPEECH_PIPELINE_NODE_ID,
        stage=PipelineStageKind.CLASSIFIER,
        column="classify",
        lane="site",
        title="Speech Pipeline",
        subtitle=f"{speech_config.extraction_method} · {speech_config.stt_engine}",
        modality="audio",
        enabled=speech_config.enabled,
        params=[
            make_param("Enabled", speech_config.enabled, "stt_enabled"),
            make_param("VAD scanner", speech_config.vad.scanner_enabled, "speech_vad_scanner_enabled"),
            make_param("VAD threshold", speech_config.vad.threshold, "speech_vad_threshold"),
            make_param("Capture policy", speech_config.capture_policy.policy, "speech_capture_policy"),
            make_param("Bearing zone range (m)", speech_config.capture_policy.bearing_range_m, "speech_capture_bearing_range_m"),
            make_param(
                "Bearing zone half-angle (deg)",
                speech_config.capture_policy.bearing_half_angle_deg,
                "speech_capture_bearing_half_angle_deg",
            ),
            make_param(
                "Wait for direction (s)",
                speech_config.capture_policy.direction_settle_seconds,
                "speech_capture_direction_settle_seconds",
            ),
            make_param("Keep audio", speech_config.audio_retention_enabled, "speech_audio_retention_enabled"),
            make_param("Extraction", speech_config.extraction_method, "speech_extraction_method"),
            make_param("STT engine", speech_config.stt_engine, "stt_engine"),
        ],
        status=PipelineStageStatus(health=_health(fusion_available) if speech_config.enabled else "off"),
        link="/settings/config#speech",
    )
    for source_node_id in audio_source_node_ids:
        add_edge(source_node_id, SPEECH_PIPELINE_NODE_ID, kind="audio", label="VAD scan", active=speech_config.enabled)
    add_edge(
        TRAJECTORY_RECORDER_NODE_ID,
        SPEECH_PIPELINE_NODE_ID,
        kind="metadata",
        label="track attribution",
        active=speech_config.enabled,
    )


def _add_alert_evidence_node(*, settings, add_node, add_edge, make_param, rules_node_id, fusion_available) -> None:
    enabled = settings.alert_evidence_clips_per_day > 0
    add_node(
        id=ALERT_EVIDENCE_NODE_ID,
        stage=PipelineStageKind.ALERT,
        column="alert",
        lane="site",
        title="Alert Evidence",
        subtitle="audio of the call that alerted",
        modality="audio",
        enabled=enabled,
        params=[
            make_param("Clips per day", settings.alert_evidence_clips_per_day, "alert_evidence_clips_per_day"),
            make_param(
                "Retention", settings.alert_evidence_retention_seconds, "alert_evidence_retention_seconds", suffix=" s"
            ),
            make_param("Max waiting", settings.evidence_clip_max_pending, "evidence_clip_max_pending"),
            make_param(
                "Held audio limit",
                settings.evidence_clip_max_held_megabytes,
                "evidence_clip_max_held_megabytes",
                suffix=" MB",
            ),
            make_param(
                "Min free disk", settings.evidence_clip_min_free_megabytes, "evidence_clip_min_free_megabytes", suffix=" MB"
            ),
        ],
        status=PipelineStageStatus(health=_health(fusion_available) if enabled else "off"),
        link="/settings/config#evidence_clips",
    )
    add_edge(rules_node_id, ALERT_EVIDENCE_NODE_ID, kind="alert", label="evidence", active=enabled)


def _add_coyote_candidates_node(
    *, settings, add_node, add_edge, make_param, classified_node_id, fusion_available
) -> None:
    enabled = settings.coyote_candidate_clips_per_night > 0 or settings.coyote_random_clips_per_night > 0
    add_node(
        id=COYOTE_CANDIDATES_NODE_ID,
        stage=PipelineStageKind.CLASSIFIER,
        column="classify",
        lane="site",
        title="Coyote Candidates",
        subtitle="label check and clips for review",
        modality="audio",
        enabled=True,  # the label check does not depend on keeping clips
        params=[
            make_param("Label min score", settings.coyote_label_min_score, "coyote_label_min_score"),
            make_param("Keep min score", settings.coyote_candidate_min_score, "coyote_candidate_min_score"),
            make_param(
                "Clips per night", settings.coyote_candidate_clips_per_night, "coyote_candidate_clips_per_night"
            ),
            make_param("Random per night", settings.coyote_random_clips_per_night, "coyote_random_clips_per_night"),
            make_param(
                "Retention",
                settings.coyote_candidate_retention_seconds,
                "coyote_candidate_retention_seconds",
                suffix=" s",
            ),
            make_param(
                "One clip per", settings.coyote_candidate_spacing_seconds, "coyote_candidate_spacing_seconds", suffix=" s"
            ),
            make_param("Night starts at", settings.coyote_candidate_day_start_hour, "coyote_candidate_day_start_hour"),
        ],
        status=PipelineStageStatus(health=_health(fusion_available) if enabled else "off"),
        link="/settings/config#coyote_candidates",
    )
    add_edge(classified_node_id, COYOTE_CANDIDATES_NODE_ID, kind="audio", label="scored clips", active=True)


def add_recording_objects_pipeline_nodes(
    *,
    settings,
    add_node: Callable[..., Any],
    add_edge: Callable[..., None],
    make_param: Callable[..., Any],
    audio_source_node_ids: Iterable[str],
    track_node_id: str,
    classified_node_id: str,
    rules_node_id: str,
    fusion_available: bool,
) -> None:
    audio_source_node_ids = list(audio_source_node_ids)
    _add_object_recording_node(
        settings=settings,
        add_node=add_node,
        add_edge=add_edge,
        make_param=make_param,
        audio_source_node_ids=audio_source_node_ids,
        fusion_available=fusion_available,
    )
    _add_trajectory_recorder_node(
        settings=settings,
        add_node=add_node,
        add_edge=add_edge,
        make_param=make_param,
        track_node_id=track_node_id,
        fusion_available=fusion_available,
    )
    _add_speech_pipeline_node(
        settings=settings,
        add_node=add_node,
        add_edge=add_edge,
        make_param=make_param,
        audio_source_node_ids=audio_source_node_ids,
        fusion_available=fusion_available,
    )
    _add_alert_evidence_node(
        settings=settings,
        add_node=add_node,
        add_edge=add_edge,
        make_param=make_param,
        rules_node_id=rules_node_id,
        fusion_available=fusion_available,
    )
    _add_coyote_candidates_node(
        settings=settings,
        add_node=add_node,
        add_edge=add_edge,
        make_param=make_param,
        classified_node_id=classified_node_id,
        fusion_available=fusion_available,
    )
