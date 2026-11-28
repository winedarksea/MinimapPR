# Field app usable — R2 session settings on the wire (Rust)

Branch `field-app-usable-r2`. Protocol minor **3 → 4**; `FIELD_FFI_SURFACE_VERSION` stays **6**.

## What landed

### Wire (minimappr-core `protocol/`)
- New `session_settings_messages.rs`: `SessionSettings`, `SessionChirpSettings`,
  `SessionClassifierMember`, exactly as the plan Appendix; kind **36** `SessionSettings` (logged).
- New wire codes (`wire_codes.rs`): `ChirpWaveformKindCode` (1 up-down HFM, 2 HFM, 3 LFM,
  4 session-coded up-down: simulator only), `ChirpScheduleModeCode` (1 silent, 2 periodic),
  `Stage1ModeCode` (1 birds, 2 drone).
- Appended last: `JoinRequest.available_classifier_model_ids`, `SessionMemberRecord.available_classifier_model_ids`.

### Core mesh
- New `mesh/session_settings_application.rs`:
  - `HostSessionOpening { host_node_id, host_descriptor, host_display_name, host_available_classifier_model_ids, session_settings }`.
    `HostSessionOpening::for_mesh_config(..)` builds one from a `MeshConfig` (simulator/tests).
  - **`FieldHostStateMachine::new_session(opening, config, preference, cell, now_ms) -> Result<(host, actions), SessionSettingsError>`**
    (moved here from `host_state_machine.rs`, which is at 481 lines). It publishes the settings as
    log entry 1, then appends the host's member record.
  - `FieldHostStateMachine::publish_session_settings(settings)`: logs the next epoch and applies the chirp
    to the host's scheduler. `host.session_settings` holds the newest one. `take_over` restores it from the mirror.
  - Helpers: wire-code ⇄ core conversions, `session_chirp_settings_from_scheduler`,
    `apply_session_chirp_settings` (applies nothing if a code is unknown), `supersedes`,
    `latest_session_settings_in_log`, `missing_classifier_model_ids`, the sound-speed law
    `speed_of_sound_for_air_temperature` (moved from FFI `mesh_tuning`) and its inverse.
- Node hook (`node_message_handling.rs::apply_logged_record`): a mirrored `SessionSettings` with a newer
  epoch is applied to `node.config.scheduler` and kept in `node.session_settings`. A record with an
  unknown code is not adopted.
- `node_state_machine.rs`: two new pub fields, `available_classifier_model_ids` (sent in `JoinRequest`)
  and `session_settings`.
- `host_membership.rs`: `admit(.., available_classifier_model_ids, self_path)`. `MemberRecord` carries the ids.
  `host_message_handling.rs` passes them through (one line). A member missing a model stays in the rota:
  `mic_only` is unchanged.

### FFI (all v6, surface number unchanged)
| API | Notes |
|---|---|
| `FieldDeviceSetup.available_classifier_model_ids: Vec<u16>` | `#[uniffi(default = [])]`; ids 3 BirdNET / 4 YAMNet / 5 drone head |
| `FieldMeshDevice::new(setup, tuning, local_now_ns, session_classifier_members: Option<Vec<FieldSessionClassifierMember>> = None)` | Host only (a joiner passing `Some` is an error). `None` means the default phone chain's enabled members (BirdNET at 0.25). Members are validated: known model id, gates in [0, 1]. |
| `FieldMeshDevice::session_settings() -> Option<FieldSessionSettings>` | Host: from construction. Joiner: once adopted. Fields: `settings_epoch, schedule_mode, periodic_round_interval_ms, schedule_lead_time_ms, slot_duration_ms, coarse_schedule_uncertainty_ms, waveform, air_temperature_c, stage1_mode, classifier_members, locally_missing_classifier_model_ids` |
| `FieldMeshDevice::update_session_settings(tuning, stage1_mode, members) -> FieldSessionSettings` | Host only. Publishes the next epoch (extra, beyond the appendix) |
| `FieldMeshDevice::rounds_skipped_before_session_settings() -> u64` | diagnostics |
| `FieldDeviceNotice::SessionSettingsApplied`, `::SessionModelMissing` | joiner, on each adoption |
| `report_classification(local_now_ns, window, scores, classifier_model_id: u16 = 3)` | every `label_id` must decode to that model's label space |
| `classification_window_pcm_le_f32_for_model(first, count, classifier_model_id)` | 3: identical to `classification_window_pcm_le_f32` (32 kHz). 4: 16 kHz windowed-sinc resample, then `apply_bounded_rms_gain(yamnet_server_profile)`. 5: error (the drone head reads YAMNet embeddings) |
| `field_mesh_tuning_limits() -> FieldMeshTuningLimits` | interval min/max, lead/slot/coarse max, temperature, chirp duration, band upper bound, peak max |
| `validate_field_mesh_tuning(tuning) -> Vec<FieldMeshTuningViolation { field: FieldMeshTuningField, detail }>` | Reports every violation. `FieldMeshTuning::validate` (construction) refuses on the first one. Field names match Kotlin `FieldSettingField` (plus `CoarseScheduleUncertaintyMs`) |
| `default_field_phone_classifier_chain_json()` | M1 |
| `parse_field_phone_classifier_chain(json) -> FieldPhoneClassifierChainView { chain_json, members: Vec<FieldChainMember> }` | |
| `set_chain_member_enabled(json, member_id, enabled) -> String` | |
| `field_phone_chain_session_members(json) -> Vec<FieldSessionClassifierMember>` | Extra: chain JSON to the host's `session_classifier_members` |
| `embedding_head_clip_decision(frame_probabilities, labels, negative_label, gates: FieldEmbeddingHeadGates) -> FieldEmbeddingHeadClipDecision` | A `None` gate takes the DroneHeadClassifier default |
| `session_label_id(model_id, row)`, `decode_session_label_id(id) -> FieldDecodedSessionLabelId` | |
| `FieldPictureEntity.horizontal_position_uncertainty_m: Option<f64>` (appended, default None) | Semi-major radius of the host's published likelihood contour (calibrated covariance plus anchor error, at `contour_sigma_multiplier` σ, about 95 % in 2-D). This is the only covariance the log carries for an entity. |
| `FieldPictureNode.available_classifier_model_ids` (appended, default `[]`) | Extra, for "model missing" chips on other phones |

Chain-function errors are `FieldFfiError::InvalidArgument { detail }` carrying the core `Display` text.
No new error variant was added.

### How a joiner adopts (`mesh_device_session_settings.rs`)
1. The node mirrors entry 1, and the core hook updates `node.session_settings` and its scheduler.
2. Before the device carries out node actions (`mesh_device_routing.rs::apply_node_actions`, one call),
   `adopt_mirrored_session_settings` rebuilds the chirp runtime from the host's chirp:
   - config, playback PCM, detector, listener geometry, localizer (new `mesh_device_chirp_runtime.rs`,
     shared with construction);
   - the joiner's own output channel and peak level are kept;
   - Stage-1 is restarted in the host's mode if it differs (`NodeRollingAudioBuffer::restart_stage1`).

   It then raises `SessionSettingsApplied`, and `SessionModelMissing` if any session model is missing locally.
3. Until the first adoption, the joiner skips `ListenForChirpRound` (counted), so it never ranges with its
   own chirp. Its emission is skipped too, because emissions are only requested for a pending round.
4. A later epoch is adopted the same way. Pending rounds are cleared because they used the old waveform.
   A record this build cannot run (unknown code, or the simulator-only coded chirp) is refused once per epoch,
   and the previous settings stay in force.

**settings_epoch:** later changes are supported end to end. The host calls `update_session_settings` and joiners
adopt within a log broadcast. Rounds already scheduled keep the previous chirp. Deciding when the UI may change
settings mid-session (U3/I1) is out of scope here. Session start alone already works with no calls.

**Chirp duration quantization:** the wire carries whole milliseconds (Appendix `duration_ms: u16`). A host given
e.g. 42.5 ms publishes and itself runs 43 ms, so host and joiners never differ. Scripted `duration_s` extras with
sub-millisecond fractions are rounded accordingly.

**Host notices:** the constructor cannot return actions, so a host that enabled a model it lacks raises no
notice. Read `session_settings().locally_missing_classifier_model_ids` instead.

## Tests
- `cargo test --workspace`: 963 passed, 0 failed (49 test binaries).
- `cargo check -p minimappr-ffi --target aarch64-linux-android`: clean.
- `minimappr-frontend` `cargo check --target wasm32-unknown-unknown`: clean (no source change needed).
- `:shared:jvmTest`: BUILD SUCCESSFUL, 114 tests, 0 failures. The regenerated bindings compile unchanged against
  every Kotlin caller: the constructor `sessionClassifierMembers = null`, `reportClassification(.., classifierModelId = 3u)`
  and the record fields are all defaulted in the generated Kotlin.
- `cargo test -p minimappr-mesh-sim --test pr_seeds`: 27 passed (the extra log entry 1 changes nothing).
- New core tests:
  - `session_settings_application` unit tests (5): wire round trip of the default scheduler, oversize refusal,
    unknown code leaves the config untouched, temperature law inverse, missing-model list.
  - `session_settings_application_tests.rs` (4): entry 1 before the member record; the joiner's models travel
    in `JoinRequest` and the member record; the node applies only the newest epoch; an unknown waveform code
    is not adopted.
- New FFI tests:
  - `tests/session_settings_session.rs` (4): a host on 11–17 kHz / 40 ms / 5 °C with BirdNET+YAMNet and a
    joiner on defaults with BirdNET only. The joiner adopts and notices both. Range 3.00 m ± 1 cm, and every
    joiner slot is detected. This was checked to fail when adoption is disabled. Also: a later epoch with Drone
    Stage-1 reaches the joiner, joiners cannot publish, member validation, the YAMNet window is 16 kHz and
    conditioned to −20 dBFS, drone-head window refused, label-space check on reports.
  - Unit tests: `mesh_tuning_limits` (3), `classifier_chain_ffi` (5), `session_picture_entities` (2).
- `protocol_messages.rs` covers kind 36. Existing FFI tests needed mechanical updates: the 4th constructor
  argument, `classifier_model_id`, and setup/JoinRequest literals. The test harness now records user notices.

## Files outside the owned list (minimal, needed to compile or hook)
- `minimappr-core/src/mesh/host_message_handling.rs`: one line, `admit` gains the ids.
- `minimappr-core/src/mesh/node_message_handling.rs`: the node apply hook.
- `minimappr-core/src/mesh/node_state_machine.rs`: 2 fields, init, the JoinRequest field.
- `minimappr-core/src/mesh/{node_thermal_latch_tests,node_split_brain_tests}.rs`, `minimappr-core/tests/protocol_messages.rs`.
- `minimappr-ffi/src/mesh_device_routing.rs`: adoption call plus the ranging gate.
- `minimappr-ffi/src/node_rolling_audio_buffer.rs`: `restart_stage1`.
- `minimappr-ffi/src/chirp_waveforms.rs`: four limit constants made `pub`, so the limits record has one source.
- `minimappr-ffi/tests/*`: mechanical updates.
- New `minimappr-ffi/src/mesh_device_chirp_runtime.rs`.

## Needed from other phases / integration
- **K2/U3:** replace `MirroredRustLimitsFieldSettingsValidator` with one backed by `validate_field_mesh_tuning`
  (map `FieldMeshTuningField` onto `FieldSettingField`; `CoarseScheduleUncertaintyMs` has no Kotlin field yet)
  and `field_mesh_tuning_limits()`. Back `FieldClassifierChainDefaults` with
  `default_field_phone_classifier_chain_json()`.
- **I1:**
  - pass `availableClassifierModelIds` (ids of Ready members from `FieldModelStore`) in `FieldDeviceSetup`;
  - a host passes `sessionClassifierMembers = fieldPhoneChainSessionMembers(settings.session.classifierChainJson)`
    to `FieldMeshDevice(...)`;
  - show `SESSION_SETTINGS_APPLIED` and `SESSION_MODEL_MISSING` (FieldSessionController's `when` has an `else`,
    so it compiles as is).
- **I2:**
  - fetch YAMNet input with `classificationWindowPcmLeF32ForModel(first, count, 4u)`;
  - report with `reportClassification(.., classifierModelId)` using `sessionLabelId(model, row)` label ids;
  - run the drone head through `embeddingHeadClipDecision`;
  - run the members in `session_settings().classifier_members` that are not in `locally_missing_classifier_model_ids`.
- **U2:** gate drawing a "pinpointed" dot on `FieldPictureEntity.horizontalPositionUncertaintyM` against a
  configured limit.
- Kotlin call sites: none needed changing.
