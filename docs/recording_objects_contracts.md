# Recording objects + speech foundation: contracts (C1 -> C2 -> C3)

Reference for the Wave 1b/2/3 packages. These contracts are the only things the
downstream packages need from the shared hot files (`config.py`, `models.py`,
`main.py`, `storage/db.py`, `core/fusion_node.py`, `core/config_groups.py`,
`core/pipeline_graph.py`); implementations live in the package-owned modules.

## Settings plumbing (all contracts)

- Each contract declares its keys as `SettingSpec(key, value_type, default, patchable, description)`
  tuples (`minimappr/core/setting_spec.py`) in its own module.
- `minimappr/core/recording_objects_settings_registry.py` aggregates them and is
  referenced once from each hot file:
  - `Settings.from_env`: `kwargs.update(recording_objects_settings_from_env())` (env var `MINIMAPPR_<KEY>`).
  - `Settings.__post_init__`: `normalize_recording_objects_setting_types(self)` + `recording_objects_setting_errors(self)`.
  - `GET /api/v1/config`: `**recording_objects_flat_config_entries(settings)`.
  - `PATCH /api/v1/config`: `recording_objects_patch_errors(coerced, settings)` (merged-view validation).
  - `settings_store.CONFIG_PATCH_ALLOWLIST.update(RECORDING_OBJECTS_PATCH_ALLOWLIST)` (patchable specs only; Path keys are env-only).
  - `config_groups.CONFIG_STAGE_GROUPS`: `*RECORDING_OBJECTS_CONFIG_GROUPS` (one non-stage group per contract).
  - `pipeline_graph.build_pipeline_graph`: `add_recording_objects_pipeline_nodes(...)` (`core/recording_objects_pipeline_nodes.py`).
- `Settings` still declares each field (slots dataclass); `tests/test_recording_objects_contracts.py`
  pins every field default to its spec default.
- Adding a key later = append a `SettingSpec` + the `Settings` field (+ validation in the contract
  module). No other hot-file edit.

## C1: recording contract

### Settings keys (`minimappr/core/object_recording_config.py`, group `object_recording`)

| Key | Type | Default | Patchable | Meaning |
|---|---|---|---|---|
| `object_recording_max_duration_seconds` | float | 300.0 | yes | Session cap; replaces hard-coded 300 s. Routes clamp requests to it; R10 implements auto-stop. |
| `object_recording_raw_write_through_enabled` | bool | True | yes | Stream raw per-node RF64 + frame timing while recording (R10/R6). |
| `object_recording_raw_root_dir` | Path | `data/recordings_raw` | no | Raw store root: `<root>/<session_id>/` (calibration-bundle layout). |
| `object_recording_raw_retention_days` | float | 14.0 | yes | Housekeeping deletes raw stores of finished recording sessions older than this. |
| `object_recording_rendered_retention_days` | float | 90.0 | yes | Housekeeping deletes whole finished recording sessions (row, work dir, artifacts, raw) older than this. |
| `object_extraction_stft_size` | int | 1024 | yes | Extractor STFT frame (power of two >= 64). |
| `object_extraction_stft_hop` | int | 256 | yes | Extractor STFT hop (0 < hop <= size). |
| `object_extraction_diagonal_loading` | float | 1e-3 | yes | Trace-relative loading of the noise covariance (probe C). |
| `object_extraction_leak_robust_enabled` | bool | False | yes | Use leak-robust loading. |
| `object_extraction_leak_robust_diagonal_loading` | float | 3e-2 | yes | Leak-robust trace-relative loading (probe C band 1e-2..1e-1). |
| `object_extraction_max_nulls` | int | 3 | yes | LCMV null budget (tetra limit 3); excess interferers become `DroppedNull`s. |
| `object_extraction_postfilter_floor_db` | float | -15.0 | yes | Wiener post-filter gain floor (<= 0 dB). |
| `object_extraction_activity_fade_ms` | float | 20.0 | yes | Raised-cosine fade at activity-gate edges. |
| `object_recording_single_node_nominal_distance_m` | float | 10.0 | yes | Distance for single-node objects (`distance_observed=False`). |
| `object_mixdown_common_gain_db` | float | 0.0 | yes | One gain for bed + all objects in the 3rd-order mixdown. |
| `object_mixdown_dither_enabled` | bool | True | yes | TPDF dither on PCM quantisation. |
| `object_mixdown_target_loudness_lufs` | float | -23.0 | yes | Mixdown loudness target. |
| `object_recording_export_formats` | str (comma list) | `adm,ambix,iamf,stems,trajectories,raw` | yes | Enabled formats (subset of `OBJECT_RECORDING_EXPORT_FORMATS`). |
| `object_render_backend` | str | `python` | yes | `OBJECT_RENDER_BACKENDS = {"python","rust_sidecar"}`. `rust_sidecar` runs the LCMV extractor in the ingest sidecar (`POST /api/v1/capture/render/object-extraction`, `minimappr-core/src/object_render`); it raises (`RustSidecarUnavailableError` / `RustSidecarExtractionError`) when the sidecar is missing, unreachable or fails: never a silent Python fallback. |
| `object_recording_trajectory_source` | str | `offline_onset_localizer` | yes | `RecordingTrajectorySourcePolicy` value (`offline_onset_localizer`, `live_track`, `live_track_else_offline`); passed to `IamfPipeline(trajectory_policy=...)` by `runtime_bootstrap`. |

Accessor: `Settings.object_recording_config() -> ObjectRecordingConfig` (frozen):

```python
ObjectRecordingConfig(max_duration_seconds, raw_write_through_enabled, raw_root_dir: Path,
    raw_retention_seconds, rendered_retention_seconds, extraction: ObjectExtractionConfig,
    single_node_nominal_distance_m, mixdown: ThirdOrderMixdownConfig,
    export_formats: tuple[str, ...], render_backend: str,
    trajectory_source: RecordingTrajectorySourcePolicy)
    .format_enabled(export_format) -> bool
ObjectExtractionConfig(stft_size, stft_hop, diagonal_loading_trace_relative, leak_robust_enabled,
    leak_robust_diagonal_loading_trace_relative, max_nulls, postfilter_floor_db, activity_fade_ms)
    .effective_diagonal_loading_trace_relative -> float
ThirdOrderMixdownConfig(common_gain_db, dither_enabled, target_loudness_lufs)
```

Constants: `EXPORT_FORMAT_{ADM,AMBIX,IAMF,STEMS,TRAJECTORIES,RAW}`, `OBJECT_RECORDING_EXPORT_FORMATS`,
`OBJECT_RENDER_BACKEND_PYTHON`, `OBJECT_RENDER_BACKEND_RUST_SIDECAR`, `OBJECT_RENDER_BACKENDS`, `TETRA_MAX_LCMV_NULLS = 3`,
`RecordingTrajectorySourcePolicy` (StrEnum; re-exported by `recording_render.recording_trajectory_sources`).

### Session columns (`capture_sessions`, additive `_ensure_columns`)

| Column | Type | `CaptureSessionRecord` field |
|---|---|---|
| `raw_store_path` | TEXT | `raw_store_path: Path \| None` |
| `render_status_json` | TEXT NOT NULL DEFAULT '{}' | `render_status: dict[str, str]` (format -> `RenderStatus` value) |
| `manifest_path` | TEXT | `manifest_path: Path \| None` |
| `object_count` | INTEGER | `object_count: int \| None` |
| `render_backend` | TEXT | `render_backend: str \| None` |
| `render_errors_json` | TEXT NOT NULL DEFAULT '{}' | `render_errors: dict[str, str]` (format or `"pipeline"` -> error) |
| `stop_reason` | TEXT | `stop_reason: str \| None` (`CaptureStopReason` value) |
| `render_audio_source` | TEXT | `render_audio_source: str \| None` (where the render reads audio: live capture buffer or raw store, chosen at stop) |

The record is the single source of truth: set fields on the record and call
`Storage.upsert_capture_session(record)` (INSERT OR REPLACE writes every column).
Helpers (`minimappr/core/capture_session_rows.py`): `capture_session_record_from_row(row)`,
`delete_capture_session_rendered_files(row)`, `delete_capture_session_raw_store(row) -> bool`,
`CAPTURE_SESSION_ARTIFACT_PATH_COLUMNS`. Storage (`storage/recording_session_store.py`, mixin):
`list_capture_sessions_ended_before(cutoff_ns, *, limit=500) -> list[dict]` (completed/failed only),
`clear_capture_session_raw_store_path(session_id)`.

Retention: `minimappr/recording_objects_retention.py::run_recording_objects_retention(*, settings, storage, now_ns, dry_run) -> dict`
runs every housekeeping cycle (`CleanupService.run_housekeeping_cycle`, summary key `recording_objects`).
Calibration captures are excluded.

### Routes (`minimappr/api/recording_routes.py`, `recording_router`)

Moved from `main.py`, same paths/responses: `POST /api/v1/capture/start`,
`POST /api/v1/capture/{id}/stop`, `GET /api/v1/capture/{id}/status`, `GET /api/v1/capture`,
`POST /api/v1/recordings`, `PATCH /api/v1/recordings/{id}/stop`, `GET /api/v1/recordings/{id}`,
`GET /api/v1/recordings`, `DELETE /api/v1/recordings/{id}`, `GET /api/v1/recordings/{id}/download?format=`.
Behaviour changes: `_CaptureStartBody.max_duration_s` defaults to the config cap and is clamped to it
(`resolve_recording_max_duration_seconds(settings, requested) -> float`); DELETE also removes the raw store.
Support modules: `api/capture_route_support.py` (`capture_pipeline_status/available/unavailable_reason`,
`build_capture_start_request`, `capture_channel_sensor_ids`, `sensor_ids_from_node_row`),
`api/ingest_worker_proxy.py` (`ingest_runtime_base_url`, `should_proxy_ingest_to_python_worker`,
`proxy_json_to_python_worker`), `api/recording_session_views.py` (`session_record_to_recording_session`,
`capture_state_to_recording_status`, `broadcast_recording_status`). R12 adds downloads/re-render here.

### Types (`minimappr/object_render/types.py`)

Convention: AmbiX ACN/SN3D; listener frame +X front, +Y left, +Z up; azimuth from +X towards +Y;
time = packet audio time in ns.

- Enums: `RenderStatus{pending,rendering,completed,failed,skipped}`, `CaptureStopReason{operator,max_duration,error,stale}`,
  `TrajectoryOrigin{offline_onset_localizer,live_track}`, `CovarianceTier{target_silent_frames,
  target_silent_frames_leak_robust,spatially_white}`, `DroppedNullReason{null_budget_exceeded,too_close_to_target}`.
- `SourceDirectionSample(time_ns, node_local_azimuth_deg, node_local_elevation_deg, node_local_distance_m,
  listener_azimuth_deg, listener_elevation_deg, listener_distance_m, distance_observed)`
- `ActivityInterval(start_ns, end_ns)` half-open, `.overlaps(start_ns, end_ns)`
- `SourceTrajectory(source_id, track_id | None, node_id, origin, samples, activity_intervals, label=None, label_category=None)`
- `DroppedNull(interferer_source_id, reason, angular_separation_deg, affected_frame_count)`
- `ExtractedStem(source_id, track_id, node_id, samples: float32[n], sample_rate_hz, start_time_ns, covariance_tier,
  nulled_source_ids, dropped_nulls, gain_notes=(), every_output_frame_nulled_source_ids=())`
- `StemExtractionSummary(source_id, covariance_tier, target_silent_frame_count, target_active_frame_count,
  diagonal_loading_trace_relative, nulled_source_ids, dropped_nulls, gain_notes=(),
  every_output_frame_nulled_source_ids=(), contributing_output_frame_count=None)`; `nulled_source_ids` = in at least one
  frame, `every_output_frame_nulled_source_ids` = in every frame that reaches the stem (Python extractor only)
- `ExtractionReport(node_id, sample_rate_hz, stft_size, stft_hop, stems, residual_bed_mic_domain, notes=())`
- `ExtractionResult(stems, residual_microphone_signals: float32[channels, n], report)`
- `RecordingRenderRequest(session_id, listener_node_id, node_ids, start_time_ns, end_time_ns, raw_store_path,
  work_dir, export_formats, render_backend, config: ObjectRecordingConfig, is_rerender=False)`
- `RenderedArtifact(export_format, status, path, error=None)`
- `RecordingRenderResult(session_id, render_backend, object_count, artifacts, manifest_path,
  extraction_reports=(), trajectories=(), errors={})`, `.render_status_by_format() -> dict[str, str]`
- Protocols: `MultiSourceExtractor.extract(*, node_id, microphone_signals, sample_rate_hz, start_time_ns,
  microphone_positions_node_local_m, trajectories) -> ExtractionResult`;
  `RecordingRenderer.render_backend: str`, `.render(request) -> RecordingRenderResult`.

### Render pipeline (R13, `minimappr/recording_render/`)

- `pipeline.IamfPipeline` (constructed in `runtime_bootstrap._build_capture_manager`): `.run(record)` renders a
  stopped session, `.rerender(request)` re-renders from the raw store, `.render(request)` is the blocking
  `RecordingRenderer` form (CLI). `.render_backend` = `ObjectRecordingConfig.render_backend`.
- Inputs: `audio_extraction.load_session_listener_audio` (live mirror or raw store, per `render_audio_source`),
  `session_render_inputs` (node geometry, other raw-store nodes, listener trajectories),
  `raw_store_audio_source` (raw store -> scratch memmap, lost frames marked).
- Engine: `object_recording_session_render.render_object_recording` -> `single_node_object_render`
  (all stems + mic-domain residual) with `time_chunked_extraction.TimeChunkedMultiSourceExtractor`
  (60 s chunks, crossfaded, memmaps) whose per-chunk extractor is
  `multi_source_extractor_for_backend(object_render_backend, ...)`
  (`object_render/rust_sidecar_extractor_client.py`); `chunked_first_order_bed` (residual A-to-B);
  `multi_node_object_render` (nearest-node stems, built, not gated); `object_recording_exports` (each format
  isolated); `session_manifest_builder` (R12 manifest; failure -> `pipeline` error key).
- Trajectory source policy (`recording_trajectory_sources.RecordingTrajectorySourcePolicy`):
  `offline_onset_localizer` (default; M7 offline localizer + track linking over the render audio,
  bearing-only, nominal distance flagged unobserved), `live_track` (stored live trajectory points),
  `live_track_else_offline` (offline only when live yields nothing; recorded as the configured fallback).
  The provider used and its notes land in the manifest (`config_snapshot.render.trajectory_provider`).
  Zero trajectories => zero objects (bed = plain A-to-B of the capture).
- Exports layout: `<work_dir>/object_exports/` (re-render: `<work_dir>/rerender_<ns>/object_exports/`):
  `<sid>_adm.wav`, `<sid>_ambix_3oa.wav`, `<sid>_audio.iamf`, `<sid>_audio_iamf.mp4`,
  `<sid>_stems/` (+ `<sid>_residual_bed_foa.wav`), `<sid>_trajectories/`, `<sid>_object_render.json`
  summary, the session manifest; `raw` references the raw store in place. Scratch
  (`<work_dir>/render_scratch`) is deleted when the render ends; session retention covers the work dir + raw store.
- Re-render registration: `_build_capture_manager` maps the capture manager to `IamfPipeline.rerender`;
  `_register_capture_rerender_handler(app)` registers it on that app's `app.state` at startup
  (`rerender_seam.register_recording_rerender_handler(handler, app_state=...)`), never process-wide.

### Qualification and offline re-render (R15)

- `minimappr/sim/separation/recording_export_scoring.py` scores what a user downloads against the
  sim scene truth: `build_scene_source_truths(ground_truth, node_orientation)`,
  `match_exported_objects_to_truth`, `score_exported_stems` (SI-SDR/SIR, stems re-projected to the
  reference capsule at the true position), `score_third_order_object_direction` (order 3),
  `score_first_order_bed_direction` (<= 3 kHz), `bed_band_energy_drop_db`, `third_octave_transfer_db`,
  `score_adm_object_speakers` (EBU render), `adm_block_timing_max_gap_seconds`,
  `probe_third_order_layouts`, `check_download_contents`.
- `tests/qualification/`: acceptance 1-6 end to end (sim scene -> `MultiSensorBuffer` -> capture manager
  from `_build_capture_manager` -> raw store + R13 render -> downloads via the routes); a declared node
  yaw (body-frame capsule offsets) stands in for a rotated node. 30-minute session:
  `MINIMAPPR_QUALIFICATION_LONG_SESSION_SECONDS=1800`; numbers: `MINIMAPPR_QUALIFICATION_MEASUREMENTS_JSON=<path>`.
- `scripts/rerender_recording_from_raw.py RAW_STORE_DIR --output-dir OUT [--config-override JSON]
  [--db SQLITE | --node-geometry JSON]` runs `IamfPipeline.rerender` without a server (window = the
  listener node's frame extent; `live_track` sources need `--db`).
- Thresholds frozen at the plan values (see `docs/recording_objects_acceptance_report.md`).

### DAG

Card `rec:site:object_render` (column `beamform`, lane `site`), edges from every `src:{node}:audio`.

## C2: source trajectories contract

### Settings keys (`minimappr/core/source_trajectory_config.py`, group `source_trajectories`)

| Key | Type | Default | Patchable | Meaning |
|---|---|---|---|---|
| `trajectory_recording_enabled` | bool | True | no (restart) | Gates the live recorder factory. |
| `trajectory_recording_flush_interval_seconds` | float | 1.0 | no | Batch flush period. |
| `trajectory_recording_max_buffered_points` | int | 4096 | no | Bounded drain->DB buffer, drop-oldest (counted). |
| `trajectory_retention_seconds` | float | 2_592_000 (30 d) | yes | Housekeeping deletes older points/intervals. |
| `track_activity_merge_gap_seconds` | float | 3.0 | yes | Activity observations of one track+label closer than this extend one interval (M8). |

Accessor: `Settings.source_trajectory_config() -> SourceTrajectoryConfig(recording_enabled,
flush_interval_seconds, max_buffered_points, retention_seconds, activity_merge_gap_seconds)`.

### Tables (`minimappr/storage/source_trajectory_store.py`, created in `Storage.initialize`)

- `source_trajectory_points(id INTEGER PK AUTOINCREMENT, track_id, time_ns, x_m, y_m, z_m` (site ENU)`,
  horizontal_major_std_m, vertical_std_m, covariance_json, reporting_node_id, contributing_node_ids_json,
  solve_id, solve_origin, capability_tier)`; indexes `(track_id, time_ns)`, `(time_ns)`.
- `track_activity_intervals(interval_id TEXT PK, track_id, start_ns, end_ns, label, label_category, node_id)`;
  indexes `(track_id, start_ns)`, `(end_ns)`.

Storage methods (mixin `SourceTrajectoryStoreMixin`):

```python
await storage.insert_source_trajectory_points(points: Sequence[SourceTrajectoryPoint]) -> int   # one executemany
await storage.query_source_trajectory_points(*, start_ns, end_ns, track_ids=None, limit=100_000)
    -> list[SourceTrajectoryPoint]       # start_ns <= time_ns < end_ns, ordered track_id, time_ns; track_ids=[] -> []
await storage.upsert_track_activity_intervals(intervals: Sequence[TrackActivityInterval]) -> int
    # ON CONFLICT(interval_id): start=min, end=max, label/category/node replaced
await storage.query_track_activity_intervals(*, start_ns, end_ns, track_ids=None, limit=100_000)
    -> list[TrackActivityInterval]       # overlapping [start_ns, end_ns)
await storage.delete_source_trajectories_older_than(cutoff_ns) -> {"source_trajectory_points_deleted",
    "track_activity_intervals_deleted"}  # called by run_recording_objects_retention
```

### Module `minimappr/core/source_trajectory.py`

- `SourceTrajectoryPoint(track_id, time_ns, x_m, y_m, z_m, horizontal_major_std_m, vertical_std_m,
  covariance_m2: tuple[3x3] | None, reporting_node_id, contributing_node_ids: tuple[str, ...], solve_id,
  solve_origin, capability_tier)`
- `TrackActivityInterval(interval_id, track_id, start_ns, end_ns, label, label_category, node_id=None)`
- `source_trajectory_point_from_observation(observation: PositionObservation, track_id) -> SourceTrajectoryPoint`
- `SourceTrajectoryRecorder` protocol: `recorder_kind: str`; `record_applied_solve(*, observation, track_id)`
  (sync, buffer-only); `record_track_activity(*, track_id, time_ns, label, label_category, node_id)`;
  `async flush()`; `close()`; `stats() -> dict`.
- `SourceTrajectoryQuery` protocol: `async trajectory_points(*, start_ns, end_ns, track_ids=None)`,
  `async activity_intervals(*, start_ns, end_ns, track_ids=None)` (M8 implements in `core/source_trajectory_query.py`).
- `NoOpSourceTrajectoryRecorder(*, reason)` (`NOOP_REASON_DISABLED` / `NOOP_REASON_NO_STORAGE`), counts ignored calls.
- `build_source_trajectory_recorder(settings, storage) -> SourceTrajectoryRecorder` — enabled + storage ->
  `TrackTrajectoryRecorder(config=..., storage=..., observation_span_seconds=localization_window_seconds)` (M8).

### Wiring

- `localized_render_handoff_hooks.build_localization_seam_collaborators` passes
  `trajectory_recorder=build_source_trajectory_recorder(host.settings, host.storage)` to
  `PositionObservationPipeline(..., trajectory_recorder=None)` (public attr `trajectory_recorder`).
- Hook: `_record_position_outcome` APPLIED branch calls `record_applied_solve(observation=entry.observation,
  track_id=outcome.track_id)`; `drain()` awaits `flush()`; `close()` calls `close()`.
  M8 also records the `apply_held_position_with_label` path and the label-aware `update_with_classification`
  of a solve whose fix never reached a track, and `track_for_classified_solve` records labelled activity
  (`record_classified_track_activity`, abstentions skipped).
- M8 added `range_projection_mode` to `PositionObservation`, `SourceTrajectoryPoint` and the
  `source_trajectory_points` table (additive column); `core/source_trajectory_query.py`
  (`StorageSourceTrajectoryQuery`, `live_track_trajectories_for_window`) derives `distance_observed` from it.
- DAG card `track:site:trajectory_recorder` (column `track`), edges `track:site -> recorder -> rec:site:object_render`.

## C3: speech contract

### Settings keys (`minimappr/core/speech_config.py`, group `speech`)

`stt_enabled` (existing key, group `classification`) now defaults to **False** and gates everything below.

| Key | Type | Default | Patchable | Meaning |
|---|---|---|---|---|
| `speech_vad_scanner_enabled` | bool | True | no | Continuous per-node VAD scanner (S1), with `stt_enabled`. |
| `speech_vad_model_path` | Path | `data/models/silero_vad.onnx` | no | Silero VAD ONNX (fetched by `scripts/fetch_silero_vad.py`, S1). |
| `speech_vad_poll_interval_seconds` | float | 0.5 | no | Scanner poll period (own task; poll `MultiSensorBuffer`, never hook append). |
| `speech_vad_threshold` | float | 0.5 | yes | Speech probability threshold, (0, 1]. |
| `speech_vad_min_utterance_ms` | float | 250 | yes | Shorter voiced runs discarded. |
| `speech_vad_max_utterance_ms` | float | 20000 | yes | Utterances cut here (>= min). |
| `speech_vad_pre_roll_ms` / `speech_vad_post_roll_ms` | float | 300 / 300 | yes | Clip padding around the voiced span. |
| `speech_audio_retention_enabled` | bool | False | yes | Off = text only; housekeeping clears any stored utterance audio. |
| `speech_audio_retention_seconds` | float | 86400 | yes | With retention on, audio older than this is deleted (text stays). |
| `speech_capture_policy` | str | `deny_listed_zones` | yes | or `allow_listed_zones_only`. |
| `speech_capture_deny_zone_ids` / `speech_capture_allow_zone_ids` | str (comma list, case kept) | "" | yes | Zone id lists. |
| `speech_capture_unzoned_action` | str | `capture` | yes | or `skip` for utterances in no zone. |
| `speech_capture_bearing_range_m` | float | 10.0 | yes | How far along its bearing a talker without a position may be, (0, 100]. |
| `speech_capture_bearing_half_angle_deg` | float | 20.0 | yes | How far either side of it, [1, 90]; 90 = every direction. |
| `speech_capture_direction_settle_seconds` | float | 2.0 | yes | With zone rules: wait this long after an utterance for its solves, [0, 10]. |
| `speech_extraction_method` | str | `clearest_channel` | yes | `clearest_channel \| delay_and_sum_beam \| lcmv_beam`. |
| `stt_engine` | str | `moonshine` | no | `STT_ENGINES = {"moonshine"}` (S2 extends with its engines). |
| `stt_language` | str | `en` | yes | Language hint. |
| `speech_attribution_min_overlap_fraction` | float | 0.5 | yes | Track activity share needed for `track_position` (S5). |
| `speech_conversation_gap_seconds` | float | 10.0 | yes | Same-zone utterances closer than this share a `conversation_id` (S5). |

Zone membership for the policy: attributed track position (`track_position` tier: a solve whose tier is
`full_3d`/`2d` and whose range was measured), else the node position (`node_bearing` / `node_only`). Stored points say
whether the range was measured (`range_projection_mode`). A live track does not, so the solves it was built from are
looked up in `RecentSolveMemory` (`core/recent_solve_memory.py`): the last 4096 localized solves, in memory only, filled
by `PositionObservationPipeline` for both the Rust and the Python path. Zones are read from storage once for each judgement
(`core/speech_current_zone_matcher.py`), not from the app's `ZoneMatcher`, which keeps them for 5 s.

Bearing sector: speech that may come from a talker of unmeasured range must also pass a test of where around the node
that talker could be (`core/speech_bearing_zone_evidence.py`, carried on `TrackAttribution.bearing_zone_evidence`). It
is skipped when the sector touches a deny zone (`skip_bearing_touches_deny_zone`), or in `allow_listed_zones_only` when
the sector is not entirely inside the union of the allow zones (`skip_bearing_not_inside_allow_zones`). The sector can
only add skips. Four sources feed it:
- One array's far solve (`range_asymptotic`, `range_boundary`, weak range observability) gives a direction and starts no
  track. Every such solve within 2 s of the voiced span that this node took part in becomes an
  `untracked_direction_attribution`, unless its label cannot speak or its track is already attributed
  (`core/speech_untracked_directions.py`). A solve without a label counts as a talker. The sector runs along the ray, in
  site axes, and ignores the placeholder distance. Only the sector judges it: `speech_capture_unzoned_action` does not
  apply, and a node inside a deny zone blocks because the sector starts there. A talker with a measured position in the
  same direction does not clear it, because a second person may stand in front of or behind the first.
- A track at a placeholder position (`range_bearing_projected`, a far solve over several arrays) gets the full circle
  around the node: its ray starts between the arrays, so from this node the placeholder can lie in another direction
  than the talker. Its position is not used for zones.
- A live track whose solves disagree, or are no longer in the memory, may or may not be at its position. Both the
  zones at that position and the full circle are tested, and either can skip it.
- Speech with no direction at all gets the full circle, because its talker may be anywhere around the node. It is
  skipped as `skip_unknown_direction_near_deny_zone` when a deny zone is within `speech_capture_bearing_range_m`, or as
  `skip_unknown_direction_not_inside_allow_zones` when the allow zones do not cover the whole circle. "No direction"
  means that no solve within 2 s points anywhere and that no track with a position or a bearing covers at least
  `speech_attribution_min_overlap_fraction` of the speech. A shorter track does not count, nor does a bird's: most of
  the speech is not theirs. Nodes with no deny zone in range are not affected, nor are nodes of unknown position.

A solve with a measured position that is on no attributed track (held back, ambiguous, not started, on a hidden track) is
collected in the same way, but judged by all the zone rules at its position, like a track heard only briefly.
Without any zone rule (no deny zone, no allow-list mode, unzoned speech captured) neither kind of solve is collected.

Tracks with a measured position and tracks of another category are judged as before. The half-angle is that of a cone,
so the sector widens with elevation and becomes the full circle once the cone contains the vertical (70 degrees up or
down by default). It is also the full circle when the ray starts more than 0.5 m (or the array radius, if larger) from
the node, or is shorter than that. When the node's position is unknown, the talker is skipped (`skip_bearing_unplaced`)
if any deny zone is listed or allow-list mode is on. Each action is counted in the pipeline status as `policy_<action>`,
skipped directions also as `policy_skipped_untracked_directions`; `attributor_stats` counts `untracked_directions`,
`utterances_without_direction`, `bearing_zone_sector_full_circle` and `bearing_zone_sector_unplaced`.

Late solves: when a deny zone is listed, allow-list mode is on or unzoned speech is skipped, an utterance is not judged
until `speech_capture_direction_settle_seconds` after it ended. Each row is judged again just before it is transcribed
and just before it is stored. A solve, a label or a zone edit that arrives in between can drop the row
(`rows_skipped_after_late_evidence`). So can an edited setting: these judgements require that both the settings the
utterance started with and the current ones permit the row, each with the sector of its own range and half-angle.
Deleting or moving a zone takes effect immediately, including for an utterance in progress; only the settings are also
judged as they were at the start. Speech skipped for lack of a direction stays skipped if a solve arrives later. What arrives after the row is stored changes nothing.
`attributor_stats` counts every judgement.

Limits of the bearing sector:
- A bearing that is wrong by more than the half-angle can miss a deny zone, and so can a talker beyond the range.
- Walls are ignored: a deny zone behind a wall still blocks.
- A solve or track labelled as a sound that cannot speak (a bird, a vehicle) gets no sector, so a talker mislabelled
  that way is judged at the track's position, or as speech with no direction.
- Speech with no direction is lost near a deny zone wherever its talker stood. Noise makes this common, because fewer
  sounds are localized. A solve the server or sidecar rejected (low confidence, implausible range) gives no direction.
- One known direction is enough: other speech in the same utterance that gave no solve is not noticed. The direction
  may also come from an unlabelled sound within 2 s of the speech that was not the talker.
- A steady unlabelled sound towards a deny zone blocks speech at that node until it gets a label.
- A lone talker with a measured position loses its row when one of its own weaker solves gave only a direction and that
  sector touches a deny zone (in allow-list mode: is not entirely inside the allow zones). `lcmv_beam` does not help
  there, because it cannot null the direction it listens to.
- `lcmv_beam` nulls a skipped direction at its bearing, not over the whole sector.
- An unlabelled sound or another person at a position in a deny zone blocks for 2 s before and after it is heard.
- In allow-list mode little far speech is captured indoors, because the whole sector must be inside. Speech with no
  direction is captured only if the allow zones cover the whole circle around the node.
  Overlap neighbouring allow zones slightly: a gap between them inside the sector blocks.

Fan-out privacy rule (S5 review): every policy-skipped track overlapping the
utterance, including tracks below `speech_attribution_min_overlap_fraction` (no row of their own,
`SpeechTrackAttributionSet.sub_threshold_attributions`) and directions without a track
(`untracked_direction_attributions`), must be in each kept row's
`ExtractedSpeechAudio.nulled_track_ids` (only `lcmv_beam` nulls; policy-skipped interferers get the first nulls, over
the whole clip, and are listed only when nulled in every output frame, which needs 20° or more between the talker and the target), else that row is dropped too
(`rows_skipped_policy_skipped_talker_not_nulled`). With
`clearest_channel` or `delay_and_sum_beam`, a skipped talker therefore suppresses the whole utterance. So does one
judged by the full circle, with any method: its direction is not known, so no null can be aimed at it.
Label-category gate (Wave 3): `SpeechTrackActivityCandidate.label_category` (live track / stored intervals);
only tracks whose category is in `SpeechTrackAttributionConfig.speech_attributable_label_categories`
(`speech`, `human`, `person`, `unknown`; None counts as unknown) get rows or policy decisions. Others (a piano)
go to `SpeechTrackAttributionSet.non_speech_interferer_attributions`: no row, but extraction nulls them. Accessor:
`Settings.speech_config() -> SpeechConfig(enabled, vad: SpeechVadConfig, audio_retention_enabled,
audio_retention_seconds, audio_dir, capture_policy: SpeechCapturePolicyConfig(policy, deny_zone_ids,
allow_zone_ids, unzoned_action, bearing_range_m, bearing_half_angle_deg, direction_settle_seconds), extraction_method, stt_engine, stt_language, stt_model_id, stt_model_cache_dir,
attribution_min_overlap_fraction, conversation_gap_seconds, transcript_retention_seconds)`;
`SpeechVadConfig(scanner_enabled, model_path, poll_interval_seconds, threshold, min_utterance_ms,
max_utterance_ms, pre_roll_ms, post_roll_ms)`. Vocabularies: `SPEECH_CAPTURE_POLICIES`,
`SPEECH_UNZONED_ACTIONS`, `SPEECH_EXTRACTION_METHODS`, `STT_ENGINES`.

### Transcript columns (`transcripts`, additive) and `models.TranscriptRecord` fields

| Column | Model field | Notes |
|---|---|---|
| `track_id` TEXT | `track_id: str \| None` | |
| `attribution_tier` TEXT | `attribution_tier: str \| None` | `track_position \| node_bearing \| node_only` |
| `zone_ids_json` TEXT NOT NULL DEFAULT '[]' | `zone_ids: list[str]` | |
| `conversation_id` TEXT | `conversation_id` | |
| `utterance_start_ns` / `utterance_end_ns` INTEGER | same | voiced span, audio time; `start_ns/end_ns` = clip incl. rolls |
| `extraction_method` TEXT | same | `SpeechExtractionMethod` value |
| `stt_engine` TEXT, `language` TEXT, `confidence` REAL | same | |
| `word_timings_json` TEXT NULL | `word_timings: list[dict] \| None` | `[{word, start_ns, end_ns, confidence}]`; None = engine has none |
| `audio_path` TEXT NULL (existing) | `audio_path` | None unless audio retention is on |

Indexes: `(COALESCE(utterance_start_ns, start_ns), id)`, `(track_id, utterance_start_ns)`,
`(conversation_id, utterance_start_ns)`.

Storage (`storage/transcript_store.py`, mixin `TranscriptStoreMixin`):

```python
await storage.insert_transcript_record(record: TranscriptRecord) -> str      # all columns
await storage.query_transcripts(query: TranscriptQuery) -> TranscriptPage
    # audio-time order (COALESCE(utterance_start_ns, start_ns), id); filters AND-ed; zone via json_each;
    # limit clamped to [1, 2000]; next_cursor None on the last page; bad cursor -> ValueError
await storage.clear_transcript_audio_older_than(cutoff_ns) -> list[str]     # nulls audio_path, returns paths
encode_transcript_cursor(audio_time_ns, transcript_id) / decode_transcript_cursor(cursor)
```

The legacy `Storage.insert_transcript(...)`, `list_transcripts`, `get_transcript`,
`delete_transcripts_older_than` are unchanged (`get_transcript` rows now include the new columns).
Retention: `run_recording_objects_retention` clears speech audio (summary key `speech_audio_files_deleted`).

### `minimappr/core/speech_contracts.py`

- Enums: `AttributionTier{track_position,node_bearing,node_only}`,
  `SpeechExtractionMethod{clearest_channel,delay_and_sum_beam,lcmv_beam}`,
  `CapturePolicyAction{capture,skip_deny_zone,skip_not_in_allow_zone,skip_unzoned,skip_bearing_touches_deny_zone,
  skip_bearing_not_inside_allow_zones,skip_bearing_unplaced}`.
- `VadSegment(start_ns, end_ns, peak_speech_probability)`
- `SpeechUtterance(utterance_id, node_id, sensor_ids, utterance_start_ns, utterance_end_ns, clip_start_ns,
  clip_end_ns, peak_speech_probability, buffer_pin_id=None)`
- `TrackAttribution(tier, track_id, zone_ids, position_m, bearing_azimuth_deg=None, bearing_elevation_deg=None,
  overlap_fraction=None, bearing_zone_evidence=None)`
- `CapturePolicyDecision(action, matched_zone_ids, reason)`, `.capture -> bool`
- `ExtractedSpeechAudio(samples: float32, sample_rate_hz, start_ns, method, notes=())`
- `WordTiming(word, start_ns, end_ns, confidence=None)`
- `SpeechToTextResult(text, confidence in (0,1], language, engine, word_timings: tuple | None = None)`
- Protocols: `VadSegmenter.feed(*, node_id, samples, sample_rate_hz, window_start_ns) -> tuple[VadSegment, ...]`,
  `.open_segment_start_ns(node_id) -> int | None`, `.reset(node_id)`;
  `SpeechTrackAttributor.attribute(utterance) -> TrackAttribution` (async);
  `SpeechCapturePolicy.decide(attribution) -> CapturePolicyDecision`;
  `SpeechExtractor.method`, `.extract(utterance, attribution) -> ExtractedSpeechAudio` (async);
  `SpeechToTextEngine.engine_name`, `.transcribe(samples, sample_rate_hz, *, language) -> SpeechToTextResult` (blocking);
  `SpeechPipeline.pipeline_kind`, `async start()`, `async maybe_trigger(*, node_id, sensor_id, event_time_ns,
  speech_confidence)`, `close()`, `status() -> dict`.
- `TranscriptConsumer = Callable[[TranscriptRecord], Awaitable[None]]`
- `TranscriptQuery(start_ns=None, end_ns=None, zone_id=None, track_id=None, conversation_id=None, node_id=None,
  attribution_tier=None, cursor=None, limit=200)`, `TranscriptPage(rows: tuple[dict, ...], next_cursor)`
- `transcript_record_from_utterance(*, transcript_id, utterance, attribution, extraction_method, stt_result,
  conversation_id, audio_path, created_ns) -> TranscriptRecord`

### Routing context, factory, routes

- Routing context: the enriched `models.TranscriptRecord` is what consumers receive. `FusionNode._on_transcript`
  broadcasts it as the live `transcript` event (`record.model_dump`) and runs `rules_engine.evaluate_transcript`,
  so track/zone/tier/conversation reach the UI and transcript rules without further wiring.
- `minimappr/core/speech_pipeline_factory.py::build_speech_pipeline(host) -> SpeechPipeline`, called once in
  `FusionNode.__init__` as `self.speech_pipeline = build_speech_pipeline(self)`; `start()` awaits
  `speech_pipeline.start()`, `stop()` calls `close()`, the routing `speech_capture` trigger calls `maybe_trigger`
  (ignored and counted by the VAD pipeline). Branches:
  - `stt_enabled=false` or `speech_vad_scanner_enabled=false` -> `DisabledSpeechPipeline` (`pipeline_kind="disabled"`).
  - enabled but `host.buffer is None` -> `UnavailableSpeechPipeline` (`"unavailable"`, `enabled=True,
    available=False, unavailable_reason`): the scanner polls the live `MultiSensorBuffer`, which only exists in
    the combined process role.
  - enabled -> `SpeechUtterancePipeline` (`"vad_utterance"`, `core/speech_utterance_pipeline.py`) with the
    `node_only` attributor (S5 replaces it), `PinnedBufferClipAudioFetcher(host.buffer)` extraction, and
    `host._on_transcript` as consumer. An extraction method with no registered extractor raises
    `SpeechPipelineUnavailableError` at build time (configuration error).

### S3 utterance pipeline wiring (S1 scanner, S2 STT)

- **Scanner (S1).** Built inside the pipeline's async `start()` (never in `__init__`) via
  `create_speech_segment_scanner(buffer=host.buffer, node_sensor_ids_provider=node_sensor_ids_from_registry(host.registry),
  vad_config_provider=lambda: settings.speech_config().vad, sink=pipeline.on_utterance)`; the Silero model loads in
  a worker thread. `SpeechUtterancePipeline(scanner_factory=async (sink) -> scanner)`; the scanner needs
  `async start()`, `async stop()`, `status()`.
- **Missing VAD model (decision).** `SileroVadModelUnavailableError` (or any scanner build error) does **not**
  propagate into `FusionNode.start()`: the pipeline sets `scanner_state="error"`, `available=False` and
  `scanner_error="<Type>: <message>"` (the message lists the searched paths) and logs one ERROR. There is no
  VAD-less fallback; nothing is transcribed until the model is fetched (`scripts/fetch_silero_vad.py`) and the
  process restarted. Rationale: speech is a secondary use case and must not take localization down.
- **Pins.** The scanner pins the buffer at `onset - pre_roll` with `MultiSensorBuffer.pin(pin_id, start_ns)` and
  passes the id as `SpeechUtterance.buffer_pin_id`; the pipeline releases it with `MultiSensorBuffer.unpin(pin_id)`
  after extraction, on a policy skip, on queue overflow, and for queued utterances on `close()`. The scanner
  releases pins of discarded runs and unemitted utterances in its own `stop()`. Note `pin` floors the start at
  wall-clock now - 5 min, so pins only protect audio whose packet time is near wall time (true for GPS/NTP time).
- **Shutdown.** `close()` stays sync: it cancels the workers, releases queued pins and schedules `scanner.stop()`
  as a task on the running loop. `async aclose()` (on every `SpeechPipeline`, including disabled/unavailable)
  does the same and awaits that stop and the cancelled workers. `FusionNode.stop()` still calls `close()`;
  switching it to `await self.speech_pipeline.aclose()` is the pending one-line hot-file change.
- **STT (S2).** `stt_engine_factory=lambda: build_speech_to_text_engine_from_config(speech_config)`, called lazily
  in the STT worker thread on the first utterance (a build failure is remembered in `stt_engine_error`). Every
  engine result passes `checked_speech_to_text_result(result, clip_start_ns=, clip_end_ns=)`; a violation is
  counted as `stt_contract_violations` and makes no row.
- **Status.** `status()` = `{enabled, pipeline_kind, available, scanner_state (not_attached|not_started|running|
  error|stopped), scanner_error, scanner: <SpeechSegmentScanner.status()> | None, extraction_method, stt_engine,
  audio_retention_enabled, queue_depth, queue_capacity, stt_engine_error, counters}`. `GET /api/v1/speech/status`
  spreads it over `{"available": True}`, so the pipeline's own `available` wins.
- Integration test: `tests/test_speech_pipeline_vad_integration.py` (real Silero model, skipped when absent;
  talker clip -> real `MultiSensorBuffer` -> scanner -> fake STT -> one transcript row, pin released).
- `minimappr/api/speech_routes.py` (`speech_router`): `GET /api/v1/speech/status`
  (`{enabled, pipeline_kind, available}`) plus the three `/api/v1/transcripts*` routes moved unchanged from
  `main.py`. **S4** adds the cursor query route and the split-process relay here.
- DAG card `cls:site:speech_pipeline` (column `classify`), edges from every audio source (`VAD scan`) and
  from `track:site:trajectory_recorder` (`track attribution`).

## Hot-file change log (for merging with the concurrent workstream)

- `config.py`: imports (registry + 3 contract modules); three marked field blocks after
  `# --- end localization overhaul ---`; one validation block after `localization_overhaul_errors`;
  `kwargs.update(recording_objects_settings_from_env())` after the `kwargs` dict in `from_env`; three accessors
  after `entity_reporting_config`; `stt_enabled` default True -> False (field and `from_env`).
- `main.py`: capture/recordings routes and transcript routes removed (moved to routers), proxy/capture helper
  defs replaced by aliased imports from `api/ingest_worker_proxy.py` / `api/capture_route_support.py`, two
  `include_router` lines, one flat-config spread, one PATCH validation line.
- `models.py`: `TranscriptRecord` gains 11 optional fields (end of class).
- `storage/db.py`: `Storage` mixin bases; capture_sessions `_ensure_columns` spread + upsert columns;
  two init lines (trajectory tables, transcript columns + indexes).
- `core/fusion_node.py`: speech construction block -> `build_speech_pipeline`, one `start()` line, `stop()` and
  `_maybe_trigger_speech_capture` use `speech_pipeline`.
- `core/config_groups.py`: `*RECORDING_OBJECTS_CONFIG_GROUPS`; `core/pipeline_graph.py`: one call.
- Non-hot shared files touched: `settings_store.py` (allowlist update), `cleanup_service.py` (retention call),
  `core/capture_session.py` (record fields), `core/position_observation_pipeline.py` and
  `core/localized_render_handoff_hooks.py` (recorder seam).
- Wave 3 integrator: `config.py` gains one field (`object_recording_trajectory_source`) at the end of the
  recording objects block.
- Wave 3 integrator: `core/fusion_node.py` `stop()` awaits `speech_pipeline.aclose()` under the existing
  `join_timeout_s` (was a bare `close()`); every pipeline kind (disabled, unavailable, utterance) implements `aclose`.
