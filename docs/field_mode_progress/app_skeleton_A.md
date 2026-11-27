# Field app skeleton — Phase A: Rust core + FFI (surface v3 → v4)

Branch `field-app-skeleton`. Plan: `let-s-make-a-plan-snappy-crane` §Phase A.

## Status

| Step | State | Where |
|---|---|---|
| 1. Shared classification windowing in core | done; PWA retargeted, wasm build clean | `minimappr-core/src/field_classification/` (scheduler, resampler, config); PWA `stage1_capture_pipeline.rs`, `capture_controller.rs` |
| 2. `FieldMeshDevice` classification seam | done | `minimappr-ffi/src/mesh_device_classification.rs` |
| 3. Couple bearing on the host | done; logged as `FieldMessage` kind 34, protocol minor 2 | `minimappr-core/src/mesh/couple_bearing.rs`, `host_couple_bearing.rs`, `call_pipeline.rs` |
| 4. `session_picture()` | done; built from the mirrored log | `minimappr-ffi/src/session_picture.rs` |
| 5. Surface v4, tests, mesh-sim scenario | done | `FIELD_FFI_SURFACE_VERSION = 4`; tests below; scenario `couple_bearing` |

## Conventions (agreed with Phase C)

- `tdoa_s` = arrival(node_a) − arrival(node_b). It is positive when the source is toward B.
- `cone_angle_rad` θ ∈ [0, π] is measured from the node_a → node_b axis: 0 is end-fire beyond B, π/2 is broadside, π is end-fire beyond A. Far field: cos θ = c·τ/d.
- `nearer_node` is the phone the source is closer to. It is `None` when |τ| ≤ `tdoa_sigma_s`, because then either end fits.
- node_a is the lower node id of the pair.
- Session times are `*_session_time_ns` on the shared session clock. Each phone derives them from its own clocks, so host and joiner agree to within the session-clock alignment (< 5 ms in the FFI test).

## Deviations from the plan

1. **The partial-binding hook already exists.** An unlocalized call record goes through the entity layer's heard-nearby absorption: same species, reporting node close by, within `BirdEntityConfig::absorption_window_seconds`. The couple bearing binds through that hook and carries the resulting `bird_entity_id`. So no new 20–30 s binding constant was added; the window is the entity config's. The couple cone does **not** soft-update the entity's position. A couple's line has no known heading, so it cannot be turned into an ENU `EntityBearing`.
2. **Clips are fetched with 2 ready nodes.** `request_clips` used to abandon any call with fewer than `minimum_clips_for_fix` (3) ready nodes. With couple bearings enabled it now fetches when 2 are ready (`CoupleBearingConfig::minimum_clips_to_fetch`). This applies in larger groups too, whenever only 2 phones pass readiness. Those calls now cost two clips from the island budget, and the bout gets a cone instead of nothing.
3. **The couple TDOA is band-limited to the call.** This was measured in the FFI two-phone test. The post-detection chirp round lands inside the clip window. Over the full 0.5–12 kHz onset band, the self-path chirp's onset spans every sub-band and gave τ = ±d/c (end-fire toward the emitter). So the onset detection and GCC-PHAT for a couple run over the detection's Stage-1 band ± `call_band_margin_hz` (500 Hz). The sub-band count is scaled so each sub-band keeps the full pipeline's width (`minimum_call_subband_count` 4). The trait method takes the call band: `measure_couple_tdoa(request, call_band, config)`. `PendingCall` now remembers `call_band`.
4. **"Reuse onset clustering and GCC-PHAT":** steps 1–2 of `localize_onset_clusters` (onsets and per-onset template-vs-search curves) were extracted into `detect_onset_frames`. The full pipeline's behaviour is unchanged. The couple pick takes one fine GCC-PHAT peak per onset frame, then a weighted median plus a MAD inlier set, and reports the inliers' weighted mean and standard error, floored at 25 µs. SRP, clustering and LM do not run for a couple.
5. **Baseline:** `IslandSyncEngine::pair_baseline_m` is read from the latest layout. A 2-node layout is exactly the chirp pair range, already speaker-geometry corrected or σ-widened. σ = hypot of the two layout σ's, floored at `range_sigma_m`.
6. **`label_id` is `u32`** in the FFI (Kotlin `UInt`), matching the core's `SpeciesScore`. Phase B's `Int` CSV row index needs `.toUInt()`.
7. **New FFI error variant `NotInSession`.** `report_classification` refuses a report before the node exists (joiner before clock lock) instead of dropping it silently.
8. **`FieldStage1Event` gained the `ClassificationWindowReady` variant.** It is shared with `FieldStage1Detector`, which never emits it. Kotlin `when` blocks need a branch.
9. **Shared FFI test fixtures.** The FFI test harness setup moved into `tests/support/two_phone_session.rs`. `PairWorld` can now render bird calls and run a truth-graded fake classifier.

## Couple-scenario numbers (`minimappr-mesh-sim`, scenario `couple_bearing`)

Setup: two phones 1.5 m apart at 1.4 m height. Seven calls: broadside, 45° toward B, 135°, end-fire beyond B and beyond A at 12 m with the bird 4 m up, and near-field 45°/135° at 2 m.
- **cone error:** logged θ against the exact TDOA's far-field-equivalent angle;
- **ray error:** θ against the horizontal direction from the midpoint, on the correct mirror ray. It includes the elevation bias of drawing a 3-D cone as a flat ray (about 12° at end-fire with the bird 4 m up at 12 m) and the near-field bias (about 20° at 2 m; the hyperbola points fix that on the plot).

**Arrival-time mode** (PR gate, 10 seeds, all pass):
- 7/7 bearings on every seed;
- cone error median 0.04–0.24°, max ≤ 0.78°;
- nearer end 6/6 right on every seed; broadside correctly `None`;
- ray error median ≈ 12°, max ≈ 20°: the geometric bias above.

**Rendered-audio mode** (real `OnsetClipSetLocalizer`, nightly `--ignored`, 10 seeds; **8 pass, 2 fail**):
- broadside and far 45°/135°: exact (≤ 0.01°).
- near field (2 m): on about half the seeds, τ is off by ±184 µs (≈ 0.74 of a 4 kHz carrier period; the identical value recurs across seeds). That puts the cone 2.6° off while it reports σ 0.9°. Every onset frame slips together, so the spread cannot reveal it.
- end-fire at 12 m: errors of 0–17.6° on passing seeds, with σ 7–15°.
- failing seeds 1234 and 8675309: the end-fire-beyond-A call came out at 136° (σ 2°) against a truth of 168°, so the cone error was 31–33°.
- nearer end right on every call of every seed.

The FFI end-to-end test (`tests/couple_session.rs`) uses a 3 m baseline and a source 8 m away at 45°. Over the real LAN envelopes, chirp-synced clocks and onset localizer, both pictures show θ = 45.52° against a truth of 45.57° (σ 0.97°).

## Tests

- core: `field_classification` (scheduler and resampler); `couple_bearing_tests.rs` (broadside, ±45°, end-fire with clamp and an impossible-TDOA error, near-field hyperbola through the true source with the far-field angle as its asymptote, robust pick combination); protocol round-trip covers kind 34.
- ffi `tests/couple_session.rs`:
  - window scheduling parity with the PWA driver (f32 chunks, 12 s deque) against the FFI (PCM16, 20 s buffer): identical window starts; 32 kHz output is 96 000 samples;
  - classification → DetectionEvent → couple bearing → host *and* joiner pictures: bearings identical, detection session times within 5 ms;
  - a joiner refuses reports before lock (`NotInSession`).
- mesh-sim: `couple_bearing` in `pr_seeds` (arrival mode) and in `audio_entity_scenarios` (nightly).

## Open items

- **Near-field σ is too small** under cycle slips; see the audio numbers. Candidates: a per-frame envelope-vs-fine consistency check, or widening σ by the carrier period when the curves are narrowband.
- **End-fire multipath in audio mode** (the 2/10 seed failures). Check whether a ground or image path wins the pick at end-fire.
- **Fake-classifier artefact (FFI test):** a classifier that labels a chirp-round trigger window as a bird produces a detection whose clip holds only the chirp. Real BirdNET should not score chirps as birds; Phase B should check this on device.
- Couple σ does not include speaker-geometry uncertainty beyond what the layout σ carries.
- The couple cone does not update entity position, and mirror disambiguation (walking-track heading, synthetic aperture, stereo phones) is still deferred, as the plan says.
- The wasm build was checked with `cargo build --target wasm32-unknown-unknown --features field-pwa`. A full `trunk build --config Trunk.field.toml` and the Playwright PWA specs were not run.

## Review fixes (2026-11-27)

### 1. Window scheduler starvation — fixed

`window_scheduler.rs`: each `TriggerOpened` overwrote the pending start, so a bird repeating every 1–2 s pushed the window later and no window was ever cut. Now:
- **A trigger never moves a pending window.** Starts wait in a queue, bounded by `ClassificationWindowConfig::maximum_pending_window_starts` (4). Overflow drops the newest trigger and counts it (`dropped_trigger_count`).
- **Covered triggers are absorbed.** A trigger counts as covered by the newest pending or just-cut window when at least `minimum_post_trigger_coverage_seconds` (1 s) of that window follows it. Otherwise the trigger queues its own window, so consecutive windows are at least window − pre-roll − coverage = 1.5 s apart.
- **Hop windows give way to real triggers.** A real trigger just before a pending hop window (trigger still open) replaces it with an earlier start. Moving a window earlier cannot starve it.
- **Late windows are clamped and deduplicated.** A start already evicted from the buffer is clamped to the buffer's first sample, and later starts the clamped window covers are dropped.
- **Strongest trigger wins.** A pending window takes the Stage-1 band and contrast of the strongest trigger inside it. Found by the FFI test: a chirp round's faint trigger (9.5–10.2 kHz) opened a window that then held the whole bird call, and its chirp band drove the couple TDOA, giving bearings at 120–150° against a truth of 45°. The old overwrite had been hiding this.
- Tests:
  - a trigger arriving while a window waits does not delay it;
  - the queue bound and its counter;
  - strongest-trigger context;
  - calls every 1.2 s, 1.5 s and 2 s for 15 s: windows are cut, every call (0.4 s) sits wholly inside some window, and spacing is ≥ 1.5 s.
- The PWA wasm build (`minimappr-frontend`, `--features field-pwa`) is clean.
- Side effect: overlapping windows can now produce two detections of one call, the trigger's own window plus an earlier window that holds it whole. The host logs them as separate calls; the FFI test now shows 4 bearings for 3 calls, all correct. Merging them is a host call-matching question and is still open.
- The FFI fake classifier now scores a window only if it holds the whole call (`BIRD_CALL_DURATION_S`). A window clipping just the first note no longer counts as a detection.

### 2. Honest couple σ — fixed (the angles did not change)

The pick code moved to the new `mesh/couple_tdoa_picks.rs`, so `onset_clip_set_localizer.rs` stays under 500 lines. σ is now √(spread² + disagreement² + cycle²), and every constant lives in `CoupleBearingConfig`:
- **Design effect.** The inliers' standard error divides by at most `maximum_effective_independent_onset_frames` (2), not by √n.
- **Disagreement.** Once rejected picks carry ≥ `disagreement_minimum_rejected_weight_fraction` (0.25) of the weight, their weighted RMS distance is added. Rendered end-fire picks split into clusters 1.1–1.4 ms apart, and the inlier gate had kept one cluster with σ 40 µs.
- **Carrier-cycle ambiguity.** Each pick records the best fine GCC peak 0.5–1.5 carrier periods away. The term rises linearly from adjacent/best = `cycle_ambiguity_minimum_peak_ratio` (0.5) up to `cycle_ambiguity_sigma_carrier_periods` (0.7) periods; the weighted median over the inliers is used. Measured on rendered audio: the curves are near-sinusoidal (effective bandwidth 300–500 Hz), with adjacent peaks at 0.95–0.99. The near-field slip of 184 µs is exactly one 5.4 kHz cycle.
- **End-fire.** The cone σ is now the half-width of acos over cos θ ± 2σ_cos, divided by 2 (`cone_sigma_interval_multiple`). It equals the first-order σ at broadside. It replaces the first-order σ capped by √(2σ_cos), which under-reported on the steep side of a biased end-fire estimate.

Rendered-audio nightly (`couple_bearing`, the 19 `PULL_REQUEST_SEEDS`). The θ values are identical before and after:

| | within 2σ | per-seed gate fails | broadside σ | far 45° σ | end-fire σ (median) | near-field σ |
|---|---|---|---|---|---|---|
| before | 96/133 = 72% (near 45°: 1/19, near 135°: 7/19, end-fire: 31/38) | 5 seeds (1234, 8675309, 20261122, 500073, 700043) | 0.38° | 1.92° | 8.8–9.0° | 0.88–1.44° |
| after | 133/133 = 100% | 0 | 1.7–2.9° | 3.2° | 12.2–12.7° | 2.0–5.4° |

- Seed 1234, end-fire beyond A: θ 136.31° against 167.75° (error 31.4°); σ went from 2.16° to 21.85°.
- Seed 8675309, end-fire beyond B: θ 44.80° against 12.25° (error 32.6°); σ went from 2.00° to 22.40°.
- **Both seeds now pass only because σ is wider. The angles are still wrong.** The end-fire multipath picks themselves are not fixed. In several failures the truth was not among any frame's picks, and 4458 µs is a lag-window-edge pick.
- Near field: the one-cycle slip (2.64°) is still there and is now within 2σ (σ ≈ 2.05°).
- The cost: clean calls report a wider σ too (broadside 0.38° → 1.7°). The ambiguity is real in these narrowband curves, even when the pick happens to be right.

Other runs:
- **Arrival-time mode (PR gate):** 133/133 within 2σ both before and after. End-fire σ went from 9.0° to 6.2°: the acos-interval form is tighter than the old bound at the true end-fire.
- **FFI two-phone test:** σ went from 0.97° to about 2.1° (the cycle term), with θ 45.52° against a truth of 45.50°.
- **New FFI geometry,** the source toward A at 135°: θ 134.48° against 134.50°. Two geometries × 3 noise seeds give 24/24 bearings within 2σ, with no floor.

Gates:
- The mesh-sim per-seed gate is now cone error ≤ 3σ, with the 0.05 rad floor removed.
- New cross-seed tests, `couple_bearing_sigma_is_honest_across_seeds`, require ≥ 85% of bearings within 2σ. One is in `pr_seeds` (arrival mode). The other is in `audio_entity_scenarios` (nightly `--ignored`, rendered); before these fixes it would have read 72%.
- The FFI test `couple_bearing_sigma_is_honest_toward_either_phone_across_noise_seeds` applies the same gate.

### 3. Session-picture time conversion — fixed

`session_picture.rs`:
- Each couple bearing and entity update now stores the island clock epoch current when it was logged.
- `centre_session_time_ns` and `last_heard_session_time_ns` are `None` when this phone's clock model is for a different island, or when its epoch has moved on since. An epoch bump means a re-reference or a domain reset.
- A record logged before any clock model for its island also gets `None`.
- Tests are in `session_picture_tests.rs`.

### 4. Out-of-range call band — fixed

`couple_onset_config` returns `CoupleCallBandError`:
- `InvalidCallBand`: non-finite or inverted;
- `OutsideOnsetBand`: the widened band overlaps 500–12000 Hz by less than `minimum_call_band_width_hz` (500 Hz).

The localizer turns these into its `Err(String)`, which skips the call. It never inverts the band.

The widened band is cut to `maximum_call_band_width_hz` (8 kHz) about its centre, so a broadband 0.5–12 kHz trigger cannot reopen the chirp round's broadband onsets. 8 kHz rather than 6 kHz because a 6 kHz cap trims the rendered calls' own band (2–8 kHz + 0.5 kHz margins = 7 kHz). Measured: with 6 kHz, every end-fire pick moved to the lag-window edge and θ clamped to the axis on every seed.

### 6. Window PCM off the capture thread (Rust half)

- New `classification_window_pcm_le_f32(first, count) -> Vec<u8>`: the same resampled PCM as little-endian f32, which crosses uniffi as one `ByteArray`. The FFI test checks that it matches `classification_window_pcm` byte for byte.
- `classification_window_pcm` stays, documented as the boxed form.
- The change is additive, so `FIELD_FFI_SURFACE_VERSION` stays 4.
- The Kotlin half is in `app_skeleton_D.md`.

## Host-side duplicate-call merge (2026-11-27)

Closes the open item from review fix 1: one phone's overlapping windows classified one call twice, so the host opened two calls and logged two `CoupleBearing` entries (FFI test: 4 bearings for 3 calls).

- **Where:** `EventMatcher::decide` (`mesh/event_matcher.rs`), the host's detection → call grouping, before any readiness query or clip fetch. The duplicate never opens a call, so no second clip fetch and no second bearing. Deduping at couple-bearing emission would have fetched clips twice and could not fix calls with a full fix.
- **Rule:** the existing coverage rule (centre within the call's shared half-window, any node and species) runs first. Then a detection folds into a remembered call when the **same node** already reported into it, with the **same top label**, and the two window centres are within `MatcherConfig::same_node_duplicate_centre_separation_s` (2 s). Merged detections join the call's member list, so a chain of overlapping windows keeps folding. The decision is `MatchDecision::SameNodeDuplicateOf`, counted in `CallPipelineCounters::same_node_duplicate_detections_folded` (also in `detections_merged_into_calls`).
- **Couple islands only.** `on_detection` sets `DetectionToMatch::fold_same_node_duplicates` when the node's clock domain among present nodes holds ≤ `COUPLE_NODE_COUNT` (2) nodes, i.e. when the call can only end as a couple bearing. With ≥ 3 nodes each call gets a fix and duplicate fixes bind to one entity by position, so folding only loses calls. Measured first with the fold unconditional: nightly `countersinging_pair` (6 phones, two cardinals answering 1.6 s apart) changed on 7 of 19 seeds. Seed 500023 dropped to one pinpointed bird because the second cardinal's answers were folded into the first's calls. With the gate, the nightly output matches the fold-disabled run (see Tests).
- **Why 2 s:** the scheduler cuts windows ≥ window − pre-roll − coverage (1.5 s) apart; a call held whole by both windows puts their centres < window − pre-roll − call length apart (2.1 s for a 0.4 s call). 2 s matches the app's display dedupe in `CoupleBearingSelection.kt`, so core and UI agree.
- **Which window wins:** the first one to arrive, which is the earlier window (it is cut first). It keeps its clip fetch and bearing; the duplicate only max-merges its species into the call's belief (if the call is still pending). A duplicate arriving after the call completed is folded without touching the logged record. There is no "better σ replaces the first" step: the second detection is never localized, so there is no σ to compare.
- `MatcherConfig` moved from `config.rs` into `event_matcher.rs` (re-exported from `config`), like `CoupleBearingConfig`, keeping `config.rs` under 500 lines.
- **Costs / open:**
  - A genuinely second call of the same species from one node within 2 s is not localized on its own. Window metadata cannot tell it from a duplicate.
  - Same node only. A duplicate seen as an earlier window on one phone and a trigger window on the other still opens two calls if the centres are > the shared half-window (≈ 0.85 s) apart; not seen in the tests.
  - Raw `DetectionEvent`s are still logged per window, so `recent_detections` in the session picture still shows both (5 detections for 3 calls in the FFI test). Only calls and bearings are deduplicated.
  - Noticed, not changed: the clip is the window centre ± 0.75 s (+ aperture, margin), but with a 0.5 s pre-roll the trigger onset sits 1.0 s before a trigger window's centre, outside the clip. Bearings were right anyway (later onset frames), but centring clips on the trigger rather than the window would be more robust.
- **Tests:**
  - `event_matcher` unit tests: the FFI case (centres 26.42 s / 28.04 s, same node and label → one call, third window chains); the negatives (other node, other label, other island, beyond the separation → new calls); and the gate off (≥ 3-node island → two calls).
  - `couple_session.rs` now asserts one bearing per call: 3 calls → 3 bearings on host and joiner. σ honesty: 18/18 within 2σ (was 24/24 with the duplicates). θ unchanged (45.51–45.52° vs 45.50°, 134.48–134.49° vs 134.50°).
  - `cargo test -p minimappr-core -p minimappr-ffi`: all green (core lib 382 passed, 1 ignored).
  - mesh-sim `pr_seeds` (release): 27/27, couple honesty 133/133 within 2σ. Nightly `audio_entity_scenarios` couple tests (`couples`, `couple_bearing`, honesty): pass, 133/133. The other nightly scenarios fail as already recorded in `closeout_D.md`, identically with the rule disabled.
  - wasm `minimappr-frontend --features field-pwa`: builds.
