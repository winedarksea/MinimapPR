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
