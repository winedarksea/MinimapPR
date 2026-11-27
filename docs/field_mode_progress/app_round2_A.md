# Field app round 2, Phase A: call onset, call identity, onset-centred clips

Branch `field-app-skeleton` (worktree `MinimapPR-field-app-skeleton`), on top of 6b00b65. Nothing is committed.
Plan: `~/.claude/plans/let-s-make-a-plan-dapper-sphinx-of-f050a28a-…md`, Phase A items 1–8.

## Wire versions (bumped only here)
- Protocol minor 2 → 3: `minimappr-core/src/protocol/field_message.rs:36`. New kind 35 `CallMembership` (`:166`).
- `FIELD_FFI_SURFACE_VERSION` 4 → 5: `minimappr-ffi/src/lib.rs`.

## What changed (file:line)

### 1. Window onset (node)
- `field_classification/config.rs:31,42`: `maximum_reported_onsets_per_window` (8).
- `field_classification/window_scheduler.rs`:
  - `ScheduledClassificationWindow` (no longer `Copy`) gains `anchor_onset_device_sample_index` (`:43`) and `onset_device_sample_indices`.
  - `PendingWindowStart.anchor_trigger_index` is set by the opening trigger (`:129`). `adopt_stronger_trigger_context` sets it together with band and contrast, so all three always come from the same trigger.
  - Hop windows start with no anchor. `attach_stage1_onsets` (`:210`) fills the onset list (the strongest 8 by flux, in time order) and gives an anchorless window its strongest onset.
  - The caller passes its detector's `onsets_in_device_range`; the scheduler itself stays buffer-agnostic.
- FFI: `node_rolling_audio_buffer.rs` `stage1_onsets_in_device_range`; `mesh_device_classification.rs:92` attaches the onsets when the window is cut.
- PWA (`minimappr-frontend/src/field/{stage1_capture_pipeline,field_message_builders}.rs`): the same attach call, and the fields on its `DetectionEvent`, so the PWA still compiles (`cargo check --target wasm32-unknown-unknown` clean) and sends onsets too.
- `node_state_machine.rs:30-41,332`: `LocalClassification` carries both fields into `DetectionEvent`.
- `protocol/detection_messages.rs:28-35`: `DetectionEvent` gets two appended fields: `anchor_onset_device_sample_index: Option<u64>` and `onset_device_sample_indices: Option<Vec<u64>>`.

### 2. Onset matching (host)
- `mesh/event_matcher.rs`, rewritten:
  - `MatcherConfig` gains `onset_match_margin_s` 0.15 and `same_node_anchor_tolerance_s` 0.03 (`:62-63`). `same_node_duplicate_centre_separation_s` is deleted.
  - `rule_distance` (`:180`) implements the plan's rules in order: (1) cross-node anchor↔anchor; (2) cross-node anchor↔onset list, same top label; (3) same node, same anchor → duplicate; (4) the shared-window centre rule, used only when either side has no anchor.
  - The tolerance is aperture/c + margin. The pipeline passes `island_delay_s`.
- Every detection now lands in a call:
  - A weak one (below `localize_to_track_score`) opens a `NewUnlocalizableCall`.
  - A strong detection joining a weak-only call returns `PromotedToLocalizable`, and the pipeline starts localizing that call under the same id.
- Unit tests: `mesh/event_matcher_tests.rs`.
- The couple gate (`COUPLE_NODE_COUNT` / `fold_same_node_duplicates`) is removed. See the decision below.

### 3. Call identity in the log
- `CallMembership { call_id, island_id: Option<u32>, anchor_reference_time_ns: Option<i64>, member_node_id, member_local_sequence, top_label_id, localizable }`, defined at `detection_messages.rs:42`.
  - `island_id` is `Option` because a node with no island clock yet still gets a call (alone, non-localizable).
  - `anchor_reference_time_ns` is the call's earliest member anchor so far.
- The detection intake moved out of `call_pipeline.rs` (which was 484 lines) into `mesh/call_pipeline_intake.rs`. `on_detection` (`:57`) returns `DetectionIntake { messages, membership }`.
- `host_message_handling.rs:25` appends the membership right after `append_detection_if_new`, for every accepted detection. That includes weak ones and merges into calls that have already completed. Joiners mirror it like any log entry.
- New counters: `weak_calls_listed`, `weak_calls_promoted`, `detections_without_island_clock`.

### 4. Onset-centred clips
- `mesh/config.rs:128-129`: `clip_pre_onset_s` 0.25 and `clip_post_onset_s` 1.25 replace `clip_half_window_s`.
- The span is carried as centre ± half (the form alignment, readiness, `call_attribution` and the localizers already take):
  - centre = onset + (post − pre)/2;
  - half = (pre + post)/2 + aperture/c + margin.
  - Anchorless calls keep the window centre with the same half. `clip_span` is at `call_pipeline_intake.rs:43`.
- `PendingCall` / `LocalizedCallRecord` gain `call_onset_reference_s`.
- The call onset is the earliest member anchor *when the call opens* (for a promoted call, its weak members count too).
- Deviation from the plan: a later merge with an earlier anchor does **not** move the clip. The first version moved it while readiness was pending. That cost rendered-audio `countersinging_pair` 4 of its 5 passing seeds (with the move 1/19, without it 5/19, baseline 4/19). The logged `CallMembership` anchor and the picture's call onset still follow the earliest anchor.
- Readiness waits for capture. When the onset-centred clip ends after the opening window's end, the readiness queries are held in a new `PendingStage::AwaitingCapture { release_at_ms }` until that span has been captured everywhere (`capture_wait_ms`, `start_readiness` in `call_pipeline_intake.rs`; the release is in `CallPipeline::tick`). This happens when an anchor sits late in its window, e.g. a call's trigger adopted into a window a chirp round opened.
  - Found by the FFI couple test: without the wait, 2 of 3 calls lost their bearing because the other phone answered `audio_still_buffered: false`.
  - Clamping the clip to the window end instead was tried and rejected: call 2's clip shrank to 1.24 s and onset detection then found 0 frames.
  - On real phones, BirdNET latency usually makes the wait 0.
- The couple bearing's time (`centre_reference_s`) is now the call onset, via `couple_bearing.rs:245` `wire_record(&LocalizedCallRecord, clip_pre_onset_s, entity)`.

### 5. Diagnostics
- `CoupleBearingRecord` gets two appended fields (`detection_messages.rs:269,275`):
  - `call_onset_reference_time_ns: Option<i64>`;
  - `first_detected_onset_offset_s: Option<f64>`. This is first host onset frame − (call onset − `clip_pre_onset_s`), i.e. measured from the nominal clip start without the delay margin, so a caught leading edge reads about 0.25.
- `PairTdoaMeasurement` / `CoupleBearingEstimate` gain `first_detected_onset_reference_s`. It is the earliest onset frame in the onset localizer (`onset_clip_set_localizer.rs:419`), and the earliest arrival in the mesh-sim stand-in.

### 6. Session picture
- See the FFI v5 surface below. The call folding is in the new `minimappr-ffi/src/session_picture_calls.rs`, a child module that keeps `session_picture.rs` at 489 lines.

### 7. Mesh-sim realism (`minimappr-mesh-sim/src/runner_actions.rs`)
- The window starts at arrival − `classification_window_pre_roll_s` (0.5, read from `ClassificationWindowConfig`). The anchor is the arrival and the onset list is `[arrival]`.
- Added: **scheduler-style trigger absorption** (`:235`). A trigger with ≥ `classification_window_minimum_post_trigger_coverage_s` (1.0 s) of the device's last classified window after it gets no detection of its own, as on a phone.
- Why the absorption is needed: without it, `flock_echo` (an echo 4 ms + path after each call) produced a second same-node detection with an anchor 30–90 ms later. That became a second call and duplicate entities (pr_seeds `flock_echo` failed on 9 seeds). A real phone would absorb the echo trigger into the open window.

### 8. Tests
- `window_scheduler`: the anchor is the strongest trigger and agrees with band and contrast; a weaker later trigger keeps the first anchor; hop windows anchor on the strongest onset or on nothing; the onset cap.
- `event_matcher_tests.rs`:
  - same-phone same-species second call 1.6 s later → 2 calls;
  - overlapping windows on one call → 1 (`SameNodeDuplicateOf`);
  - cross-phone windows 1.2 s apart on one call → 1;
  - cross-phone anchors beyond tolerance → 2;
  - song anchor↔onset-list match (and none for another label);
  - no-anchor fallback to the shared-window rule;
  - weak → listed → promoted.
- `minimappr-ffi/tests/couple_session.rs`:
  - 3 calls → `picture.calls.len() == 3`, each heard by both phones, localizable, with its couple bearing;
  - every detection has a call id; host and joiner list the same call ids;
  - every call's first host onset is a note of the call (offset in [0.15, 1.12] s), and at least one bearing catches the leading edge (0.25 ± 0.1 s).
    - Measured: call 1 = 0.21 s, call 2 = 0.73 s, call 3 = 0.47 s.
    - For calls 2 and 3 the host's onset detection first fires on note 3 / note 2 of four identical notes, although note 1 is inside the clip. This is open; check it on the bench (`first_detected_onset_offset_s` distribution).
  - `heard_by_node_ids` is the set of phones that *classified* the call; the rota can leave one phone off duty, so it can hold only one of the two phones;
  - the bearing's `call_onset_session_time_ns` equals its `centre_session_time_ns`.
- `session_picture_tests.rs`: membership folding (earliest onset, best label, promotion, detection tagging).
- `tests/protocol_messages.rs`: a `CallMembership` round trip plus the new fields.

## Couple-gate decision: removed
Both the gate-on and gate-off runs used the new matcher (`fold_same_node_duplicates = clock_domain_node_count <= 2` vs always true):
- `cargo test -p minimappr-mesh-sim --test pr_seeds -- --nocapture`: gate on 27/27, gate off 27/27. The per-seed summary lines are **identical** (empty diff).
- `cargo test --release -p minimappr-mesh-sim --test audio_entity_scenarios -- --ignored --nocapture`: gate on and gate off both 4 passed / 5 failed. The per-seed summary lines are **identical** (empty diff).

The reason they match: rule 3 needs the same anchor from the same node. The sim never classifies one trigger twice, and with absorption it never classifies a covered echo either. On phones, rule 3 folds only one trigger cut into two windows, which is a true duplicate at any island size.

## Baseline comparison (6b00b65 vs this change)
Baseline captured before any edit. The rendered `countersinging_pair` baseline was re-run at HEAD in a clean temporary worktree and is deterministic (identical lines).

### pr_seeds (arrival-time mode, `cargo test -p minimappr-mesh-sim --test pr_seeds`)
- Baseline: 27/27. Now: 27/27.
- 11 of 476 per-seed summary lines changed, all small and all passing:
  - `countersinging_pair` worst error, e.g. 500073 0.22 → 0.17 m;
  - `thermal_shedding` worst error, e.g. seed 7 0.60 → 1.13 m, still inside the gate;
  - `couple_bearing` ray error 0.01°;
  - `offline_host_loss` 35.00 → 34.99 m.
- σ honesty: 133/133 within 2σ, before and after.

### Nightly rendered audio (`cargo test --release -p minimappr-mesh-sim --test audio_entity_scenarios -- --ignored`)
- Baseline at 6b00b65 is already red: 4 passed / 5 failed (`collinear_trail`, `countersinging_pair`, `flock_echo`, `omni_to_localized_dedup`, `same_band_two_species`).
- Now: 3 passed / 6 failed. `asymmetric_bouts` is newly red on one seed.

Failing seeds out of 19:

| scenario | baseline | now |
|---|---|---|
| asymmetric_bouts | 0 | 1 (10187: "1 of 2 bouts localized") |
| collinear_trail | 9 | 4 |
| countersinging_pair | 15 | 14 |
| flock_echo | 17 | 19 |
| omni_to_localized_dedup | 13 | 9 |
| same_band_two_species | 19 | 19 |
| total | 73 | 66 |

- `couple_bearing`: 19/19 seeds, 7/7 calls bearing'd and nearer end 6/6 right on every seed, before and after. Cone-error medians moved both ways (e.g. seed 1 0.03° → 2.55°, seed 9001 0.04° → 2.64°, seed 1234 max 31.4° → 18.3°).
- couple σ honesty (rendered): 133/133 within 2σ, before and after.
- `asymmetric_bouts` seed 10187 is a clip-span effect. The weak bout's onset cluster had one node with a TDOA ("cluster has 1 nodes with a TDOA"). It passes with `clip_pre_onset_s` 0.35 or 0.5, and with the old symmetric 0.75/0.75. I kept the plan's 0.25 because Phase D's scorer and the bench expect a ~0.25 s first-onset offset. Raising it to 0.35 is the obvious lever if the nightly must stay green; it moves the expected offset to 0.35.
- How the rendered `countersinging_pair` was diagnosed (single-scenario runs; each factor reverted in turn):
  - every factor except the merge-time clip move reverted: 1/19 passing seeds;
  - the same, without the clip move: 6/19;
  - the final configuration without the move: 5/19;
  - baseline: 4/19;
  - clip span alone (symmetric 0.75/0.75): 2/19;
  - no absorption, centred windows, coverage for anchored detections, or no `CallMembership` entries: 1/19 each (each with the move still in).
  - Conclusion: the move was the cause, and it was removed.

## Known limits
- **A song longer than the window spacing** (≥ 1.5 s between window starts) gives one anchor per window, so it can list as several calls. Each such call is still one call across phones.
- **Calls closer than the window spacing share a window.** The window reports the strongest trigger as anchor, and the weaker call is one of its onsets, not a call of its own.
- **Postcard and `#[serde(default)]`**: postcard is not self-describing, so `#[serde(default)]` does not let a minor-3 build decode a *shorter* minor-2 body. Decoding fails at the end of input; I checked postcard 1.2 `SeqAccess`. The same holds for the minor-1 precedent. So "an old peer" in matching rule 4 really means a hop window with no onset. Mixed minor-2/minor-3 sessions are not supported (the phones ship together).
- **Clip placement** uses the anchors known when the call opens (see item 4).
- **Matching tolerance**: aperture/c + 0.15 s. For a 0.6 m couple that is about 0.152 s. If bench `anchor_onset_session_time_ns` deltas between phones exceed it (an echo picked as strongest trigger), widen `onset_match_margin_s`.
- **Promoted calls**: a promoted call's `species_belief` starts from the promoting (strong) detection only. Weak members are listed but do not add to the belief.

## FFI v5 surface for Phase E (Kotlin)

### `FieldStage1Event.ClassificationWindowReady` gains
- `anchorOnsetDeviceSampleIndex: ULong?`
- `onsetDeviceSampleIndices: List<ULong>`

### `FieldClassificationWindow` gains the same two fields
It is no longer `Copy` in Rust; in Kotlin it is a plain data class.

**`report_classification(localNowNs, window, speciesScores)`** has an unchanged signature. The shell must echo **every** field of the announced window, the two onset fields included, into the `FieldClassificationWindow` it passes (`FieldSessionController.kt:168`). Passing `null` / `emptyList()` still works, but the host then falls back to centre-coverage matching and window-centred clips for that detection.

### `FieldSessionPicture.calls: List<FieldPictureCall>` (new, oldest first, capped at 50)
- `callId: ULong`
- `labelId: UInt?`: top label of the best-scoring member detection.
- `bestScore: Float?`
- `heardByNodeIds: List<UInt>`: ascending.
- `detectionCount: UInt`: windows folded into the call.
- `onsetReferenceS: Double?`
- `onsetSessionTimeNs: Long?`: the call onset as session time.
- `localizable: Boolean`
- `coupleBearingCallId: ULong?`: equals `callId` when the call's bearing is among `coupleBearings`; join on it.

### `FieldPictureDetection` gains
- `callId: ULong?`
- `anchorOnsetSessionTimeNs: Long?`

`recentDetections` stays one per window, for debugging.

### `FieldPictureCoupleBearing` gains
- `callOnsetSessionTimeNs: Long?`
- `firstDetectedOnsetOffsetS: Double?`

`centreReferenceS` / `centreSessionTimeNs` now carry the call onset when there is one.

### JSON contract mapping (Phase D keys)
- `calls[]`: `call_id`, `label_id`, `best_score`, `node_ids` ← `heardByNodeIds`, `detection_count`, `onset_session_time_ns`, `localizable`, `bearing_call_id` ← `coupleBearingCallId`. `common_name` comes from the label table.
- `detections[]`: `call_id`, `anchor_onset_session_time_ns`.
- `bearings[]`: `call_onset_session_time_ns`, `first_detected_onset_offset_s`.
- `nodes[].display_name` is Phase C, not here.

### Bindings
`field_ffi_surface_version()` now returns 5. Regenerate the Gobley bindings.

## Review fixes

### 1. A same-species answer no longer chains into the first call through the other phone
- Before: A [anchor 26.0, onsets 26.0/27.6] opens call 1. B [anchor 27.6, same onsets] joins call 1 by rule 2. A's next window [anchor 27.6] then joins call 1 by rule 1 through B's anchor. The second bird never got its own call.
- Fix (`event_matcher.rs`): rules 1 and 2 skip a call if the detecting phone already has a member there whose anchor differs by more than `same_node_anchor_tolerance_s`. One phone cannot hear one call at two onsets. B still joins call 1 in step 2, because nothing there contradicts it.
- New unit test `a_same_species_answer_does_not_chain_into_the_first_call_through_the_other_phone` runs exactly that sequence and expects 2 calls.
- Mesh-sim now fills `onset_device_sample_indices` with every call arrival inside the window that clears the Stage-1 trigger SNR. It keeps the strongest few, up to `ClassificationWindowConfig::maximum_reported_onsets_per_window`, in time order. Before, the list held only the anchor. pr_seeds produce 2052 windows with more than one onset.
- pr_seeds: 27/27. All 609 per-seed lines are identical at HEAD, with the fix, and with the fix plus sim onset lists. HEAD plus sim onset lists differs on one line: countersinging_pair seed 271828, worst error 0.04 → 0.03 m.
- Nightly rendered audio: 3 passed / 6 failed in all three runs (fix only; fix plus onset lists; HEAD plus onset lists). Failing seeds match the post-phase-A numbers exactly: asymmetric_bouts 1, collinear_trail 4, countersinging_pair 14, flock_echo 19, omni_to_localized_dedup 9, same_band_two_species 19. `couple_bearing` is green.
  - Summary lines: fix only and fix plus onset lists are identical.
  - Against HEAD plus onset lists, one line differs: countersinging_pair seed 700043, worst 2.47 → 2.58 m.
  - The sim's countersinging answers rarely put both onsets in both phones' windows with the same top label, so the rendered gate does not exercise this case much. The unit test is the real guard.

### 2 and 3. Postcard: mixed minors are unsupported, and the LAN join now refuses them
- The frame header (`WireHeader { major, minor, kind }`) has always carried the minor, so a host can see a joiner's minor on its `JoinRequest` without a wire change.
- `protocol::decode_wire_header` reads the header alone. `peer_runs_same_protocol_minor` is the policy check. `JOIN_REQUEST_MESSAGE_KIND_ID` names kind 1, and `every_message_kind_round_trips` asserts it.
- `mesh_device_lan.rs` checks the header before decoding the body, because an older body fails to decode. A frame from a peer on another minor (or another major) is dropped and counted (`refused_other_protocol_minor_frames`). Each side raises `FieldDeviceNotice::PeerRunsDifferentAppBuild` once per peer.
  - A host answers that peer's `JoinRequest` with `JoinCodeKeyExchange { flight: KeyExchangeFlight::Rejected }`. This reuses the existing refusal code; its doc now covers this case.
  - The refusal's own header carries the host's minor, so a joiner with this build trips the same check and gets the notice.
  - The joiner is never admitted: no `SessionMemberRecord` is logged.
- Kotlin shows that notice as "Other phone runs a different app build: install the same build on every phone".
- Tests:
  - `minimappr-ffi/tests/protocol_minor_join_gate.rs`: host refusal plus a single notice; the joiner gets one notice and never joins.
  - `protocol_messages.rs::an_older_minor_body_does_not_decode_but_its_header_is_readable` documents the postcard failure.
- Limits:
  - A joiner on a build from before this gate gets no readable error. It never joins, and the host shows the notice.
  - The relay transport (`minimappr-transport::relay_client_session`) has no gate yet. It still decodes and drops undecodable frames.
  - `FieldDeviceNotice` gained a variant within round 2, so `field_ffi_surface_version` stays at 5.
- Docs: the `field_message` and `protocol` module notes, and every `#[serde(default)]` comment, now say that minor bumps need the same build on every phone.
  - Postcard ignores `serde(default)`, so older → newer fails.
  - Newer → older only tolerates trailing bytes at the end of the frame. `DetectionEvent` inside kind 21's `Vec` shifts every later byte.
  - The attributes are kept because they are harmless and help JSON.

### 4. Notification no longer re-posts on clock refits
- `NotificationSpeciesSummary.rendersSameAs` compares title and text only. The service's final `distinctUntilChanged` uses it, so a refit that shifts `newestCallSessionTimeNs` without changing the wording does not re-post.
- The age is still worded from the freshest call time.
- New test: `NotificationAgeTextTest.aClockRefitThatKeepsTheWordingRendersTheSame`.

### 5. Python scorer times anchorless calls
- `call_scoring.score_calls` now takes `detections`. A call with no `onset_session_time_s` uses the earliest `recent_detections` window start for its `call_id`, as Kotlin's `speciesRows` does. `score_session` passes the merged detections.
- New test: `test_an_anchorless_call_is_timed_by_its_earliest_detection_window`.

### Verification
- `cargo test --workspace`: 906 passed, 0 failed, 12 ignored, no warnings.
- `pr_seeds`: 27/27. The nightly results are above.
- `gradlew_local.sh :shared:jvmTest :androidApp:assembleDebug`: build successful; 66 JVM tests, 0 failures.
- pytest `tests/test_field_app_call_scoring.py tests/test_field_app_playlist.py`: 14 passed.
- `minimappr-core/tests/protocol_messages.rs` is now 589 lines (557 before; it was already over 500).
