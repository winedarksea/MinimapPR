# Point-network localizer bake-off (E8)

Should the sidecar run onset clustering live for point-only networks, or
keep today's localizer? Point-only means several single-mic or omni nodes
(phones, point sensors) spread over a site, where no node can give a bearing
on its own. Live onset clustering is shadow-only until this bake-off says
otherwise (localization overhaul plan, "Not in this round").

Harness: `minimappr-mesh-sim/src/bakeoff_localizers.rs` and its `bakeoff_*`
helper modules. The adoption rule lives in `bakeoff_decision.rs`. It was
committed (cadbec7) before any held-out seed was scored.

## How to run

| What | Command | Cost |
|---|---|---|
| Nightly / full | `cargo run --release -p minimappr-mesh-sim --example point_network_bakeoff -- --markdown out.md` | 3 min on 8 threads (measured, see Results) |
| Historical settings | add `--settings historical_pre_km_range` (see Settings profiles) | same |
| Fresh held-out seeds | add `--held-out-base <N>`; a nightly can pass the date | same |
| One scene, every candidate | `... --example point_network_bakeoff -- --seed 7` | about 1 s |
| Opt-in test | `cargo test --release -p minimappr-mesh-sim --test point_network_bakeoff -- --ignored --nocapture` | same as the full run |
| Default-suite smoke | `cargo test -p minimappr-mesh-sim --test point_network_bakeoff` | under 1 s |

The smoke tests check one easy scene, which the Cartesian solve (behind a
repaired front-end) and onset clustering must both localize, and run the
whole protocol on one tuning seed and one held-out seed.
`easy_scene_is_localized_by_production` records the production front-end
finding below; it was `#[ignore]`d until the band split fixed it.

## Scenes

Each seed gives one scene. Every scene is rendered by the Layer 1 simulator
(`minimappr-sim`), which models spherical spreading, ISO 9613-1 absorption, a
ground reflection, and independent ambient and self-noise per device. Audio
is 24 kHz mono per node. Ranges are in `bakeoff_config.rs::SceneDrawConfig`.

- **Layout:** 3–8 nodes. The site spread is log-uniform from 20 m to 1 km,
  and nodes keep a minimum separation. Nodes stand 1.2–1.8 m above the ground.
- **Event:**
  - one bird (50 %);
  - two simultaneous birds, the second starting 0–250 ms after the first and
    at least 20 % of the spread away (30 %);
  - one continuous harmonic source with a soft 0.4 s fade-in, standing in
    for a drone (20 %).
- **Bird calls:** FM sweep, tonal whistle, trill or harsh, centred at
  2–5.5 kHz, 0.2–0.5 s long, 85–100 dB SPL at 1 m.
- **Clocks:** all GPS-locked (40 %), all NTP (40 %), or mixed GPS/NTP with
  one free-running node half the time (20 %).
  - Each node's true offset is drawn at its class's declared sigma, so the
    declared uncertainty is honest: GPS 1 µs, NTP 2 ms, free-running 50 ms
    (the server's `localization_clock_class_uncertainty_seconds` defaults).
  - NTP clocks drift up to ±10 ppm and free-running clocks up to ±50 ppm.
  - A node stamps sample n as n / fs, so a window cut on the shared stamped
    timeline carries the real clock error.
- **Positions:** 40 % of sites have hand-measured nodes; at such a site each
  node is hand-measured with probability 0.6.
  - A hand-measured node states a 0.3–1.5 m accuracy, and its entered
    position is off by a draw at that sigma.
  - Other nodes are surveyed at 0.1 m.
- **Trigger:** the first node whose 32 ms frame RMS stands 8 dB over its
  noise floor starts a solve, then a 0.8 s cooldown. These are the
  `localization_trigger_noise_floor_relative_db` and
  `trigger_cooldown_seconds` defaults.

## Candidates

| Candidate | What it is |
|---|---|
| `production_gcc_phat_lsq` | Today's point-network path. (1) The sidecar's event window: an 80 ms node-local window, grown by the cross-node lag beyond half of it on each side, with the lag capped at `localization_coverage_total_cap_seconds` = 1 s (the results below were measured with that cap; since the km-range change the lag is the layout's baseline / c bounded at 10 s, which the harness now models, so production equals the uncapped diagnostic for every bake-off layout). (2) GCC-PHAT pairs with the shipped per-pair front end: every point-network pair is cross-node, so 50–11 000 Hz (Nyquist-clamped) with a 20 % Tukey taper since the band split (2026-11-25, see Production findings 1); 50–3430 Hz and a rectangular window before. (3) The server's default `python_cartesian` re-solve: pairs weighted by inverse variance on pair clock uncertainty (P9), the SRP steering direction as a bearing prior, and the SciPy-parity Cartesian solver. With no re-solve it falls back to the sidecar estimate. |
| `production_sidecar_srp` | The sidecar's own SRP estimate from the same call, with clock-offset covariance (`localization_single_node_solver = rust`). Diagnostic. |
| `production_uncapped_window` | Production with the 1 s lag cap lifted. Diagnostic. |
| `production_repaired_front_end` | Production with the lag cap lifted, a 20 % Tukey taper on the window, and a 50–11 000 Hz band. Diagnostic: it separates the front-end from the solver. Since the band split it differs from `production_uncapped_window` only if the shipped cross-node band or taper is changed. |
| `onset_clustering_shadow` | `onset_clustering::localize_onset_clusters`, as the sidecar would run it live. It gets one window per trigger, from one layout lag plus 0.5 s before the trigger to two layout lags plus 1 s after. Accepted clusters with at least 3 TDOA nodes that pass the Field Mode noise-onset gate become fixes. Its covariance carries the R5 policy: the cluster covariance plus each node's clock sigma and position sigma / c, propagated through the reference-TDOA Jacobian (`bakeoff_covariance_propagation.rs`). The SRP grid reach is the only tuned knob: the core default, or 1.5× aperture. |

Every candidate's fixes pass the server's handoff gates (`gate_handoff_localization`):

- an unobservable range mode makes a bearing ray, not a fix (a scoring
  protocol choice: the app keeps such a fix with a confidence haircut);
- a fix more than `localization_max_range_m` (6000 m) from the contributing
  centroid is dropped;
- the range-proportional covariance ceiling applies (`min(max(1.0 × range,
  30 m), 5000 m)`).

## Settings profiles

Every report opens with an "Effective settings" table: the profile name and
the solver and gate values the run used. Pick a profile with `--settings`:

| Setting | `current_production` (default) | `historical_pre_km_range` |
|---|---|---|
| SRP far-field max range | 5000 m | 1000 m |
| Re-solve radial search bound | 5000 m | unbounded |
| Gate: max range from centroid | 6000 m | 1200 m |
| Gate: origin backstop | none | 5000 m |
| Covariance ceiling (absolute) | 5000 m | 1000 m |

`current_production` is the application's defaults
(`minimappr/core/localization_overhaul_config.py`, `minimappr/config.py`,
the sidecar CLI and worker defaults); `tests/bakeoff_settings_parity.rs`
parses those sources by constant name and fails if they drift apart.
`historical_pre_km_range` is what E8 still carried after the km-range change
(7191046) moved the app's envelope, and it is the configuration behind every
result recorded before 2026-11-26, including the 0.491 recall run.
Everything else (scenes, band policy, event span, trigger, scoring) is shared.

The confidence and GDOP gates ship disabled and are not modelled. Neither is
the low-frequency lateral widening, which never fires at these baselines.

## Metrics (held-out seeds)

- **Attribution:** each fix's cues pick the scripted call that is sounding
  nearest that moment at that node. The cues are the trigger for production
  and the led onsets for onset clustering. No position is consulted.
- **Recall:** the fraction of scripted calls whose primary fix lands within
  max(5 m, 10 % of the aperture) horizontally. The primary fix is the first
  fix attributed to the call.
- **Median and p90 error:** horizontal error of the primary fix, over calls
  that have one.
- **95 % coverage:** the fraction of primary fixes whose stated horizontal
  covariance contains the truth, meaning e^T S^-1 e ≤ chi-square₂(0.95).
  This is E3's scoring restricted to the plane, since point layouts rarely
  observe height. A singular or missing covariance counts as a miss.
- **Two-caller attribution error:** in two-bird scenes, the fraction of fixes
  that are not within the gate of the call their cues point to. These are
  merged, swapped or ghost fixes.
- **Solve cost:** wall time per candidate invocation.

### Claim axes (reported only; added 2026-12-12)

Recall and coverage mix four different claims. The report also scores each
separately, per call, with a miss rate (eligible calls with no claim /
eligible calls) and an overclaim rate (wrong claims / claims). None of this
feeds the primary table or the decision rule. Code:
`bakeoff_claim_scoring.rs`, `bakeoff_claim_summary.rs`; every threshold is in
`ClaimScoringConfig` (`bakeoff_claim_config.rs`, under `ScoringConfig::claims`).

Claims are read from each candidate's fixes *before* the reportability gate,
then put through the same gate, because a fix gated for unobservable range
is still published as a bearing ray. Attribution is the same cue rule as above.

| axis | eligible | claim | correct | overclaim |
|---|---|---|---|---|
| heard (triggers) | every call | a scene trigger whose node/time lies within `heard_attribution_tolerance_s` (0.1 s) of the call's direct-path sounding interval at that node; the same for every candidate | – | a trigger within the tolerance of no call (rate over triggers) |
| heard (candidate) | every call | a trigger as above, or one of the candidate's fixes whose cues lie within the same 0.1 s of the call | – | a fix whose cues lie within the tolerance of no call (rate over the candidate's fixes) |
| directed | calls heard by the candidate | the first attributed fix that passes every reportability gate except range observability: published, or a finite in-range bearing ray (out-of-range and non-finite fixes are demoted to omni and claim nothing, whatever their range mode) | azimuth from the measured layout centroid within `bearing_tolerance_deg` (10°) of the truth's, or horizontal error within the recall gate (sources near the centroid, where azimuth is ill-conditioned) | the bearing is outside both |
| bounded range | heard calls where range is geometrically observable: ≥ `range_observable_minimum_node_count` (3) nodes, layout not near-collinear, source within `range_observable_max_centroid_distance_aperture_multiple` (1.0) × aperture of the centroid | the first attributed *published* fix (the primary fix, with its clamped covariance) | its stated horizontal 95 % region contains the truth (exactly the primary coverage test) | the region excludes the truth, or no valid covariance |
| height | heard calls on a volumetric layout (vertical node std ≥ `height_observable_vertical_to_horizontal_std_ratio` (0.1) × major horizontal std) | the published fix's stated vertical half-width (z_q × σ_z) is at most `height_claim_max_half_width_m` (20 m, wider spans ground to treetop) | \|z error\| / σ_z ≤ z_q | outside it, or no valid vertical variance (a height stated without a region) |

z_q is the two-sided normal quantile at `ScoringConfig::coverage_confidence_level`
(0.95 → 1.960 = √χ²₁(0.95)), derived in code, not configured separately.
Attribution for directed / range / height stays the nearest-call cue rule of
the primary metrics (no tolerance), so those axes score the same fixes the
primary table does; only "heard" applies the tolerance.

A claim on an ineligible call is still scored correct or overclaimed; it just
cannot be a miss. Every E8 layout is coplanar (node heights 1.2–1.8 m), so
height is never eligible and its miss rate is "–"; every height claim there is
a claim the geometry does not support unless it is correct by luck.

**Layout shape** (from the measured positions): near-collinear when the
minor/major std of the horizontal node positions is below
`collinear_minor_to_major_std_ratio` (0.25), or when there is no horizontal
spread at all (degenerate); otherwise volumetric when the height test above
passes, else coplanar.

**Per-axis coverage** (for the covariance calibration, C5): for each primary
published fix, the error is projected on three axes: radial (horizontal,
from the measured layout centroid towards the truth), tangential
(horizontal, perpendicular to it) and vertical. Each axis is covered when
|e·u| / √(uᵀSu) ≤ z_q. A fix with no covariance, or a non-positive or
non-finite variance on an axis, counts as *not covering* on that axis (as in
the primary coverage and the range/height claims). Radial and tangential are
undefined, and left out of their denominators, for a source within
`radial_axis_minimum_centroid_distance_aperture_fraction` (0.001) × aperture
of the centroid; each axis therefore reports its own denominator.
"Std scale needed" is the coverage-level percentile of |e·u| / √(uᵀSu)
(no stated variance = unbounded) divided by z_q: the factor that axis's
stated std would need for nominal coverage. It is a diagnostic for which
covariance term is short, not a proposed inflation.

## Decision rule (pre-registered)

The seeds are split. Seeds 1–40 are tuning seeds: they only choose the onset
grid reach, and production runs at its shipped defaults. Held-out seeds start
at 2 000 001. Seeds 1 000 001–1 000 012 were looked at while the harness was
being built, so they are excluded.

Onset clustering is recommended for live adoption only if, on the held-out
seeds, all of the following hold against `production_gcc_phat_lsq`:

1. Recall gain is at least +0.05 absolute, and the one-sided 95 % paired
   bootstrap lower bound is above 0. The bootstrap resamples seeds 2000 times.
2. On calls both candidates fixed, the ratio of p90 errors (onset over
   production) is at most 1.10.
3. 95 % coverage is at least production's minus 0.02.
4. The two-caller attribution error rate is at most production's plus 0.05.
5. Guard: criterion 1 also holds against the stronger of the two production
   front-end diagnostics, judged by held-out recall.

If 1–4 pass and 5 fails, the gain comes from production's front-end, not
from its solver. The verdict is then "keep production; repair its front-end".

## Results

The full run was done once, on 2026-11-25, at commit cadbec7. It used 40
tuning seeds and 200 held-out seeds (2 000 001–2 000 200), giving 265 calls
in 65 two-caller scenes, 103 single-bird scenes and 32 continuous-source
scenes. No seed failed. Wall time was 182 s on 8 threads (680 CPU-s), built
with `--profile test`, where mesh-sim, sim and core run at opt-level 3 but
other dependencies (rustfft, nalgebra) do not. Release solve times will be
lower; the ratios between candidates are what matter.

The onset grid reach was tuned on the tuning seeds. The core default scored
recall 0.347 (p90 205 m) and 1.5× aperture scored recall 0.327 (p90 108 m),
so the core default was chosen.

### Held-out results

| candidate | calls | recall | calls fixed | median err (m) | p90 err (m) | 95 % coverage | 2-caller attribution err | median solve (ms) |
|---|---|---|---|---|---|---|---|---|
| production_gcc_phat_lsq | 265 | 0.302 | 126 | 2.3 | 91.7 | 0.540 | 0.545 | 90 |
| production_sidecar_srp | 265 | 0.147 | 74 | 7.6 | 141.5 | 0.649 | 0.586 | 90 |
| production_uncapped_window | 265 | 0.313 | 128 | 1.8 | 77.4 | 0.523 | 0.523 | 91 |
| production_repaired_front_end | 265 | **0.453** | 149 | **1.1** | **67.0** | 0.557 | **0.400** | 122 |
| onset_clustering_shadow | 265 | 0.298 | 164 | 13.8 | 133.5 | 0.378 | 0.602 | 1588 |

### Decision

| criterion | passed | evidence |
|---|---|---|
| recall gain over production | no | gain −0.004; one-sided 95 % lower bound −0.065 |
| matched-call p90 error ratio | no | 1.241 over 105 calls both fixed (limit 1.10) |
| coverage not worse | no | onset 0.378 vs production 0.540 |
| two-caller attribution not worse | no | onset 0.602 vs production 0.545 (limit +0.05) |
| guard vs `production_repaired_front_end` | no | gain −0.155; lower bound −0.213 |

**Verdict: keep production; onset clustering stays shadow-only.** It fails
every criterion. It publishes more fixes (164 calls fixed against 126), but
they are less accurate: median 13.8 m against 2.3 m. It is the only candidate
that localizes anything on a 3-node site (recall 0.256, 43 calls), and the
only one that beats production on tonal whistles (0.321 against 0.125).
Neither win offsets the losses elsewhere. It also costs about 18× more per
solve, rising to about 12 s at spreads of 343 m or more, so a live version
would have to run off the audio hot path.

### Slices worth reading (recall / p90 m / coverage)

| slice | production | repaired front-end | onset |
|---|---|---|---|
| spread < 100 m (114 calls) | 0.316 / 32.8 / 0.50 | 0.544 / 10.3 / 0.54 | 0.333 / 36.3 / 0.51 |
| spread 100–343 m (101) | 0.277 / 91.7 / 0.55 | 0.396 / 69.2 / 0.54 | 0.287 / 101.7 / 0.30 |
| spread ≥ 343 m (50) | 0.320 / 205.5 / 0.60 | 0.360 / 200.6 / 0.65 | 0.240 / 235.1 / 0.24 |
| single bird (103) | 0.398 / 66.6 / 0.58 | 0.650 / 7.8 / 0.58 | 0.437 / 113.4 / 0.43 |
| two birds (130) | 0.146 / 141.8 / 0.49 | 0.246 / 121.6 / 0.52 | 0.192 / 133.5 / 0.29 |
| continuous source (32) | 0.625 / 51.9 / 0.52 | 0.656 / 60.3 / 0.58 | 0.281 / 150.3 / 0.44 |
| FM sweep first call (67) | 0.179 / 189.7 / 0.48 | 0.403 / 90.3 / 0.51 | 0.343 / 108.6 / 0.51 |
| tonal whistle (56) | 0.125 / 128.8 / 0.65 | 0.268 / 121.6 / 0.60 | 0.321 / 59.5 / 0.27 |
| all GPS clocks (93) | 0.366 / 54.3 / 0.57 | 0.527 / 13.7 / 0.56 | 0.312 / 123.6 / 0.47 |
| all NTP clocks (113) | 0.239 / 128.8 / 0.58 | 0.389 / 121.6 / 0.58 | 0.283 / 140.8 / 0.30 |
| 3 nodes (43) | 0 / – / – | 0 / – / – | 0.256 / 38.8 / 0.31 |
| all surveyed (168) | 0.321 / 71.9 / 0.63 | 0.500 / 57.1 / 0.67 | 0.304 / 137.0 / 0.34 |
| has hand-measured node (97) | 0.268 / 124.9 / 0.37 | 0.371 / 107.6 / 0.33 | 0.289 / 123.6 / 0.46 |

The every-slice table for all five candidates comes out of the CLI
(`--markdown`).

## Band split by pair type (2026-11-25)

Finding 1 below is fixed by splitting the GCC-PHAT front end by pair type
(`minimappr-core/src/localization_band_policy.rs`, mirrored in
`minimappr/core/localization_band_policy.py`; owner decision: the ceiling is
a property of each array's geometry):

- **Intra-array pairs** stop at the array's own alias ceiling c / (2 · d_max)
  over its solving mics: the SIRITH tetra's widest pair is 52.5 mm, so
  ≈ 3266 Hz (not 3430); the planar's 50 mm diagonal gives ≈ 3432 Hz.
  `localization_band_max_hz` now defaults to 0 (derive per array); a positive
  value overrides every array. Plain PHAT, no taper.
- **Cross-node pairs** use `localization_cross_node_band_max_hz` (11 000 Hz,
  0 = Nyquist), a `localization_cross_node_window_taper_fraction` (0.2) Tukey
  taper and PHAT-β whitening, `localization_cross_node_phat_beta` (0.7; 1 =
  plain PHAT, spectrum rescaled to unit mean magnitude so SRP sums stay
  level-independent).
- `localization_band_min_hz` (50 Hz) applies to both. The Python window
  filter is now that floor only. The Python solvers applied the cross-node
  front end like the sidecar but left their intra-array pairs on every bin
  (masking them moved single-tetra house finch solves onto the
  radial-refinement divergence). Superseded 2026-12-07: both engines mask
  intra-array pairs, and the divergence was the Python SRP path ignoring the
  far-field radial bound (TODO "Single-node GCC-PHAT front end").

**Why β.** Plain PHAT over the wide band raises a band-limited source's empty
bins to the signal's weight. Two sub-sample contracts caught it: the mixed
planar + point acceptance scene and the GPS-locked planar + tetra replay
(400–3200 Hz noise sources, 0.5-sample lag tolerance) missed by up to 1.5 and
2.3 samples (3430 Hz cross band: 0.1). A relative-magnitude bin floor fixed
them but cost E8 a quarter of its recall (tuning seeds 0.521 → 0.354–0.396 at
20–40 dB), so it was dropped. β = 0.8 / 0.7 / 0.6 bring the replay's worst
lag error to 0.54 / 0.21 / 0.10 samples.

**Tuning** (non-held-out seeds; production recall / p90 m / coverage). Seeds
2–40 (48 calls): legacy 3430 Hz + rectangular 0.417 / 83.1 / 0.667; 3430 +
taper 0.417 / 25.4 / 0.808; 11 000 + no taper 0.479 / 35.9 / 0.733; 11 000 +
taper 0.1 / 0.2 / 0.3: 0.479 / 0.521 / 0.500; 8 000 + 0.2: 0.500; Nyquist
(12 000) + 0.2: 0.500 (all plain PHAT). Then β on seeds 2–200 (256 calls,
11 000 Hz + 0.2): β 1.0 0.422 / 50.6 / 0.796; β 0.8 0.465 / 51.9 / 0.755;
β 0.7 0.449 / 36.3 / 0.775. β = 0.7 was chosen: it meets the lag contracts
with margin and has the best p90 and better coverage than 0.8, for 4 fewer
calls.

Held-out (seeds 2 000 001–2 000 200, same protocol as Results), production
before → after:

| metric | before (f37c543) | after |
|---|---|---|
| recall | 0.302 | **0.460** |
| calls fixed | 126 | 150 |
| median / p90 error (m) | 2.3 / 91.7 | 1.0 / **63.1** |
| 95 % coverage | 0.730 | 0.753 |
| two-caller attribution error | 0.545 | 0.368 |
| single bird recall / p90 m | 0.398 / 66.6 | 0.650 / 20.3 |
| two birds | 0.146 / 141.8 | 0.269 / 128.8 |
| continuous source | 0.625 / 51.9 | 0.625 / 21.0 |
| FM sweep first call | 0.179 / 189.7 | 0.373 / 132.9 |
| tonal whistle first call | 0.125 / 128.8 | 0.375 / 119.8 |
| all-GPS clocks | 0.366 / 54.3 | 0.548 / 17.7 |
| spread < 100 m | 0.316 / 32.8 | 0.579 / 3.2 |
| spread ≥ 343 m | 0.320 / 205.5 (cov 0.68) | 0.260 / 217.9 (cov 0.59) |

(The "before" coverage is the branch head's 0.730, which includes the
position-accuracy term added after the first run's 0.540.) The gap to
`production_uncapped_window` (0.491, p90 57.7 m) is the 1 s lag cap, which
also explains the ≥ 343 m slice, the one slice that got worse; that is the
kilometre-range settings item in `TODO.md`, not the front end. Onset
clustering still fails every criterion (verdict unchanged). Median solve time
was 60 ms after against 83 ms before, on different machine loads.

**Array bearings** were checked before shipping (synthetic tetra and planar,
48 directions × 2/10/100 m, 16 and 48 kHz, 20 and 6 dB SNR, 80 ms windows cut
mid-call): the tetra's 3266 Hz derived ceiling and the old 3430 Hz give the
same bearing error within noise on noise bursts, harmonic calls and tones,
and the same share of range-projected solves at 3–8 m; the planar is
unchanged (3432 Hz). A taper on intra-array pairs made tonal and harmonic
bearings clearly worse (tetra 16 kHz harmonic call p90 4° → 69°, 1.5 kHz
tone median 9° → 35°; planar FM sweep median 11° → 30°), so the taper was
scoped to cross-node pairs. (2026-12-07: that came from the magnitude peak
search taking the negative lobe half a period away; with a positive-lobe
search and PHAT-β 0.7, intra-array pairs now take a 0.05 taper, see TODO.) Three white-noise SRP fixtures sit on a knife
edge that flips with the band or β alone (single tetra near/far at ~5 m and
~90 m; the tight multinode layout at 10 m); they are pinned to the setting
they were written at, with the probe in their comments.

Other gates on the same change: the bird gate (`scripts/server_track_gate.py`)
all-on rows are identical to the branch head (onset clustering localizes
those scenes); its `baseline` rows (the Python GCC-PHAT path, recall 0 at the
head) move by several metres under any band change, including the legacy
band, so they are not a usable signal (`gate_flock_echo` baseline now recalls
0.67 individuals). In E5 (full matrix), the 100 m NTP hand-measured
planar + point strict xfail passes in every run and left the known gaps, the
100 m NTP GPS one passes 3 of 5 runs and moved to the flaky list, and no
passing cell regressed (41 passed; the one failure, the 1 km four-node
hand-measured cell, also fails at the branch head).

### With the geometry-derived event span (merged branch, 2026-11-25)

The km-range change derives the event span from the layout's largest baseline / c
(bounded at 10 s) instead of the 1 s cap. Re-run on the fully merged branch,
held-out seeds: production recall 0.491 (156 calls fixed), median 1.0 m, p90
57.7 m, 95 % coverage 0.769, two-caller attribution error 0.362. Production now
equals `production_uncapped_window` on every bake-off layout. The verdict is
unchanged: onset clustering (recall 0.298, p90 133.5 m) stays shadow-only.

### Under the application's current settings (2026-11-26)

Both settings profiles re-run on the same 40 tuning and 200 held-out seeds
(release build, 8 threads, other builds sharing the machine):

| production_gcc_phat_lsq, held-out | `historical_pre_km_range` | `current_production` |
|---|---|---|
| recall | 0.491 | 0.491 |
| calls fixed | 156 | 157 |
| median / p90 error (m) | 1.0 / 57.7 | 1.0 / 63.1 |
| 95 % coverage | 0.769 | 0.771 |
| two-caller attribution error | 0.362 | 0.373 |
| solves gated: range unobservable / out of range | 3 / 2 | 2 / 2 |
| wall time | 269 s | 213 s |

The historical profile reproduces the recorded run exactly (every
production and onset figure above it). The current settings leave recall
unchanged: one two-caller call that the unbounded re-solve sent to an
unobservable range now gets a bounded fix, but it lands outside the gate,
which raises p90 and the attribution error slightly. Every 3-node site still
fails (`srp_phat_degraded_partial_array` ×32), and no bake-off site is larger
than 1 km, so the wider envelope has nothing to recover here. These figures
do not establish kilometre-range bearing recall. Onset clustering is
identical under both (recall 0.298, p90 133.5 m), and so is the verdict.

### Claim axes and per-axis coverage (2026-12-12)

Both profiles re-run on the same 40 tuning and 200 held-out seeds with the
claim scoring added. Every primary figure (held-out table, decision, slices,
failure reasons) is byte-identical to the same commit without it; only the
solve-time column moves. On this branch (main + Wave 2) the primary numbers
are: `current_production` recall 0.491, 157 fixed, median / p90 0.9 / 63.1 m,
coverage 0.777, attribution error 0.373; `historical_pre_km_range` 0.491,
156, 0.9 / 57.7 m, 0.776, 0.362 (coverage and median moved slightly from the
2026-11-26 figures above before this change, with Wave 2).

Claim axes, held-out, `current_production` (`production_gcc_phat_lsq`;
eligible / claims, miss rate / overclaim rate; heard by triggers and by the
candidate agree for production, and neither ever overclaims):

| slice | calls | heard miss | directed | bounded range | height (claims, overclaim) |
|---|---|---|---|---|---|
| all | 265 | 0.283 | 190 / 159, 0.163 / 0.176 | 178 / 157, 0.140 / 0.223 | 90, 0.422 |
| single bird | 103 | 0.097 | 93 / 77, 0.172 / 0.052 | 86 / 75, 0.163 / 0.147 | 43, 0.349 |
| two birds | 130 | 0.485 | 67 / 58, 0.134 / 0.379 | 63 / 58, 0.095 / 0.379 | 28, 0.571 |
| continuous source | 32 | 0.062 | 30 / 24, 0.200 / 0.083 | 29 / 24, 0.172 / 0.083 | 19, 0.368 |
| 3 nodes | 43 | 0.326 | 29 / 0, 1.000 / – | 21 / 0, 1.000 / – | 0 |
| coplanar layout | 246 | 0.276 | 178 / 155, 0.129 / 0.168 | 178 / 153, 0.140 / 0.222 | 89, 0.416 |
| near-collinear layout | 19 | 0.368 | 12 / 4, 0.667 / 0.500 | 0 / 4, – / 0.250 | 1, 1.000 |

Under `historical_pre_km_range` only directed differs: 156 claims, miss
0.179, overclaim 0.160 (its unbounded re-solve sends three bearing rays out of
range, which now claim no direction). The two-bird heard miss is the trigger
model: a second caller starting inside the first caller's trigger cooldown
gets no trigger of its own. Onset clustering hears more (candidate heard miss
0.215, fix heard overclaim 0.025; its led onsets reach the second caller) but
overclaims every other axis: directed 0.471, bounded range 0.622, height 0.491.

Per-axis 95 % coverage of the published primary fix, `production_gcc_phat_lsq`
(the radial, tangential and vertical denominators are equal on every slice
here: no E8 fix lacks a stated variance and no source sits on the centroid;
std scale needed as radial / tangential / vertical):

| slice | fixes per axis | radial | tangential | vertical | std scale needed |
|---|---|---|---|---|---|
| all (`current_production`) | 157 | 0.796 | 0.841 | 0.669 | 3.05 / 6.77 / 6.26 |
| all (`historical_pre_km_range`) | 156 | 0.795 | 0.840 | 0.667 | 3.05 / 6.77 / 6.26 |
| coplanar layout | 153 | 0.791 | 0.837 | 0.667 | 3.05 / 6.77 / 6.26 |
| near-collinear layout | 4 | 1.000 | 1.000 | 0.750 | 0.77 / 0.76 / 2.03 |
| single bird | 75 | 0.853 | 0.907 | 0.760 | 1.37 / 1.30 / 4.67 |
| two birds | 58 | 0.672 | 0.690 | 0.552 | 137.6 / 55.8 / 8.67 |
| continuous source | 24 | 0.917 | 1.000 | 0.667 | 1.20 / 0.64 / 44.4 |
| spread < 100 m | 71 | 0.873 | 0.915 | 0.704 | 1.63 / 1.30 / 6.26 |
| spread ≥ 343 m | 28 | 0.750 | 0.821 | 0.679 | 3.05 / 51.2 / 44.4 |

Reading it for the covariance calibration:

- **Vertical is the short term.** Every E8 layout is coplanar, yet production
  publishes a narrow-enough height on 90 of 157 fixes and 42 % of those
  exclude the truth. Vertical coverage is 0.67 overall and 0.76 even on
  clean single-bird scenes, where the horizontal axes are near nominal.
- **Horizontally, radial is shorter than tangential** (0.79 vs 0.84 on
  coplanar layouts; 0.85 vs 0.91 single-bird), as expected when range is
  weaker than bearing; on single-bird scenes the needed scale is modest
  (1.37 / 1.30).
- **Two-caller scenes drive the horizontal shortfall**: their misattributed
  fixes (the wrong bird, hundreds of metres off) need scale factors of
  50–140, which no covariance term should absorb. They are an attribution
  problem, not a covariance one.
- **Near-collinear layouts publish almost nothing** (4 fixes from 19 calls,
  directed miss 0.667), so they cannot yet say which term is short; the
  collinear question needs a targeted scene set.
- 3-node sites claim nothing on any axis (C2's gap).

### Primary numbers after C1, and the covariance calibration (C5, 2026-12-12)

**The primary numbers shifted with C1** (cross-node clock search margin on
the pair search window). On main 2e2ce835 (C1, C3 with its flags off, C6),
`current_production` is recall 0.494, 157 fixed, median / p90 1.0 / 67.0 m,
coverage 0.777, attribution error 0.373 (recorded before: 0.491 / 63.1 m);
`historical_pre_km_range` is 0.494, p90 57.7 m. These are the "before"
figures below.

C5 adds two covariance terms after the observability (so position, range
mode, confidence and therefore recall are unchanged by construction), in the
Python Cartesian re-solve and its Rust port alike (parity fixture
`tests/fixtures/supplementary_covariance_parity_cases.json`):

- **Shared-clock correlation** (`clock_correlation_covariance.py`,
  `tdoa_clock_correlation_covariance.rs`). Inverse-variance pair weights
  already hold each pair's clock variance, but as if independent per pair;
  one node's offset moves all its pairs together, so with all pairs of N
  equal clocks the clock information was counted N/2 times over. The term
  adds `G K Gᵀ − G diag(k) Gᵀ` (the cross-pair part), in the base's fit
  scale: the base is `σ_eff² (JᵀWJ)⁻¹`, `σ_eff` the weighted residual rms
  floored at one interpolated sample, so the term is multiplied by
  `(σ_eff / σ_ref)²` like everything else the weights state. The harness now
  passes each node's declared clock std, as the server does from the solve
  provenance.
- **Plane mirror** (`plane_mirror_covariance.py`,
  `tdoa_plane_mirror_covariance.rs`, also on the sidecar SRP covariance).
  Most vertical misses were fixes on the reflection of the source through
  the node plane, stated ~1 m wide. The term weighs the fix against its
  mirror by their likelihood on the reference arrivals (independent timing
  noise; each node's clock and position as an offset its sensors share, so a
  single array's own geometry is not blurred by its GPS error) and adds
  `w (m − p)(m − p)ᵀ`; a volumetric layout rules the mirror out and adds
  nothing. Layout shape is judged in metres against `c σ_eff`: coincident
  sensors add nothing, a line adds the whole ring of points at the fix's
  distance from it (`ρ² (3/2 r rᵀ + 1/2 t tᵀ)`). Where another mechanism
  already owns the twin it is not added: a half-space-constrained planar node
  (D7, Python solve and sidecar SRP) and the onset single-array path
  (`onset_height_resolution`).

Held-out, `production_gcc_phat_lsq`, before (main 2e2ce835) → after (C5
with its review fixes):

| metric | before | after |
|---|---|---|
| recall / fixed / p90 (m) | 0.494 / 157 / 67.0 | 0.494 / 157 / 67.0 |
| 95 % coverage (horizontal) | 0.777 | 0.847 |
| coverage all GPS / all NTP / mixed | 0.897 / 0.651 / 0.806 | 0.914 / 0.794 / 0.833 |
| per-axis radial / tangential / vertical | 0.796 / 0.841 / 0.682 | 0.866 / 0.866 / 0.981 |
| std scale needed radial / tangential / vertical | – / – / 6.26 | 2.12 / 4.57 / 0.89 |
| height claims, overclaim rate | 90, 0.411 | 37, 0.027 |
| bounded-range overclaim | 0.223 | 0.153 |

The fit scale on the clock term accounts for all of 0.822 → 0.847 (and NTP
0.730 → 0.794): without it the run reproduces the first C5 numbers exactly;
the mirror's shared-offset noise model and metre thresholds leave E8
unchanged. `production_sidecar_srp` vertical coverage 0.831 → 0.974
(horizontal unchanged, 0.870). What is left of the horizontal shortfall:
9 of 157 primary fixes are gross (> 10 σ; wrong cycle or wrong bird), which
no covariance should absorb; the rest is radial and tangential on NTP sites,
the linearised range at weak radial observability.

The terms are added after the observability, so the range-observability
gates downstream do not move with them where the solve's covariance feeds
them directly. Bearing fusion (default off) reads a single-node cone's
lateral std from the stored covariance: the clock term is zero for one node,
a volumetric array's mirror term ~0 and a half-space planar node's off, so
only a planar node with `half_space: none` (its elevation sign genuinely
open) states a wider cone.

## Production findings (reported when found)

The bake-off changed no production behaviour. These findings come from it:

1. **The GCC-PHAT front-end loses most point-network calls.** *Fixed by the
   band split above (recall 0.302 → 0.460).* The repaired
   front-end raises recall from 0.302 to 0.453 and cuts single-bird p90 error
   from 66.6 m to 7.8 m with the same solver. Lifting the lag cap alone does
   little (0.313), so the gain comes from the two causes below. Both were
   diagnosed during development on a scene with six surveyed GPS nodes over
   a 60 m site and one loud 0.44 s FM sweep, longer than the 0.3 s event
   window. The test `easy_scene_is_localized_by_production` keeps that
   configuration. Before the band split the production fix landed 10 m off,
   outside the 6 m gate, while the repaired front-end and onset clustering
   both passed; it now passes too.
   - **Band ceiling.** The band is 50–3430 Hz (`localization_band_hz`, chosen
     to stop PHAT reversing bearings on the compact tetra). It discards most
     of the energy of a 3.4–7 kHz call. On the development scene every pair
     lag came out wrong, and the re-solve diverged. With the band widened to
     11 kHz and the window tapered, the same Cartesian solve landed 0.4 m
     from the truth.
   - **Zero-lag bias from a rectangular cut.** The event window is centred on
     the trigger, so it often ends while a call is still loud at every node.
     That cut is the same broadband step at the same sample index on every
     channel, and PHAT whitening makes it the strongest feature. On the
     development scene with the full band, every cross-node pair read a lag of under
     0.2 ms against true lags of 3–70 ms. A plain time-domain
     cross-correlation found the true lags, and so did a 20 % Tukey taper.
     A compact array never shows this, because its true lags are near zero
     anyway. The cause is `gcc_phat.rs::phat_correlation` with no taper (the
     Python `localization.gcc_phat` has none either), fed by
     `localization_event_span.rs` windows.
2. **Three-node point networks never localize.** The sidecar SRP needs 4
   channels (`srp_phat_degraded_partial_array`) and `rust_tdoa_solve.py`
   needs 4 sensors. That is 35 of the 200 held-out sites, so 3 nodes and a
   2-D fix are unsupported.
3. **Hand-measured position accuracy never reaches the published
   covariance on the default handoff path.** Coverage drops from 0.63 at
   all-surveyed sites to 0.37 at sites with a hand-measured node.
   - `position_std_m` reaches the sidecar provenance and the Python-ingest
     pair weights (`tdoa_measurements.py`).
   - Neither the sidecar SRP covariance nor the `rust_tdoa_solve.py`
     re-solve adds it.
   - The owner decision ("stated accuracy widening the error") is therefore
     not met on this path. Onset clustering with the propagation added here
     holds 0.46 on those sites.
4. **Production covariance under-covers even when clocks and positions are
   honest.** Coverage is 0.57 with all-GPS clocks and 0.63 at all-surveyed
   sites, against a stated 0.95. The pair-weight clock policy (P9) does not
   make up for multipath and two-caller confusion.
5. **The re-solve can diverge to 10⁸–10⁹ m on bad pairs.** The solver labels
   these `range_bearing_projected`, so the handoff gate demotes them. In
   the held-out run, 28 production solves were gated for an unobservable
   range, and the divergent ones are among them. They are harmless today,
   but only because of the gate.

## Pair weights from measured timing error (2026-12-24)

**Decision: a pair's weight stays its GCC-PHAT quality Q.** A curve fitted to the measured timing error gives better
positions, but the stated 95 % region then holds the truth less often, so it failed the rule set beforehand. Tool:
`scripts/measure_pair_timing_weights.py`; E8 takes the curve through `--pair-quality-curve`.

**Timing error against Q** (56,520 pairs in 3,240 synthetic scenes). A gross error is over 1 ms, or over half the pair's
lag range. For same-node pairs Q says almost nothing: 22-40 % gross errors at every Q.

| Q, cross-node pairs | spread without gross errors | gross errors |
|---|---|---|
| under 0.52 | 97 µs | 72 % |
| 0.52-0.55 | 32 µs | 62 % |
| 0.55-0.58 | 9.4 µs | 37 % |
| 0.58-0.61 | 5.3 µs | 12 % |
| 0.61-0.64 | 4.7 µs | 4 % |
| 0.68-0.72 | 2.0 µs | 0.4 % |
| 0.80 and up | 0.5 µs | 0 % |

Seven curves were compared on development seeds and the best one was scored on held-out seeds. Its weight is 0.003 at
Q 0.51, 0.03 at 0.53, 0.31 at 0.56 and 1 from 0.62 up. `2Q - 1` gained less. Error ratio is new over old error, the
geometric mean over scenes. The table compares only scenes that both weightings solved.

| held-out set | median error | p90 error | error ratio | coverage of the 95 % region |
|---|---|---|---|---|
| solver scenes, direct ingest | 35.8 → 33.3 m (not significant) | 939 → 751 m | 0.855 | **0.514 → 0.488** |
| solver scenes, sidecar | 34.0 → 30.5 m | 710 → 622 m | 0.865 | **0.600 → 0.554** |
| E8, application settings | 1.01 → 0.97 m | 33.2 → 26.2 m | 0.928 | 0.900 → 0.895 (not significant) |

The new weighting also solves 1-2 % more scenes. With each weighting scored over all of its own fixes, the gain is smaller:
p90 error 1,016 → 810 m (direct) and 766 → 718 m (sidecar), medians within 1.2 m, and the same loss of coverage.

One position cell got worse on the sidecar path: far, strong calls, median 77 → 100 m. With dozens of cells checked, this could
be chance.

The region and the confidence are built from the RMS of the *weighted* residuals (`cartesian_tdoa.py`), so a lower weight on
bad pairs also shrinks the region. The next section separates the two.

### Retry with a region that ignores the curve (2026-12-25)

**Decision: the region change ships, the curve still does not.** The region was the problem, but with it fixed the curve no
longer lowers p90 error: the outlier step below had already taken most of its gain. Shipped, in Python and Rust: the residual
RMS behind the stated region is multiplied by the M factor below. Positions, range modes and weights do not change.

What was tried, on top of the outlier step:

- **Region:** residuals and covariance use today's pair weights, whatever weights the position solve used. The residual RMS is
  also multiplied by sqrt((M - 1) / (M - 4)) for M microphones, because the pairs come from only M - 1 independent delays,
  three of which the position uses up. The confidence uses the same residuals, without that factor.
- **Curve:** the earlier one, refitted for cross-node pairs only. Same-node pairs keep Q.
- **Outlier scale:** 30 µs instead of 100 µs.

On development seeds the curve with today's region moved coverage by -0.017 (direct) and -0.027 (sidecar), not significant.
With the separated region, before the M factor, the same curve moved it by +0.048 and +0.055. That confirms the cause. The
combination above was the best of those compared. It was then scored once on fresh seeds, against a rule written down first:
median and p90 error both lower, no far or faint cell clearly worse, coverage not lower, on each ingest path. Errors and
ratios are over the scenes that both versions solved; brackets are 95 % intervals.

| fresh seeds | median error | p90 error | error ratio | coverage of the 95 % region |
|---|---|---|---|---|
| 4,320 solver scenes, direct ingest | 22.3 → 20.9 m (n.s.) | **638 → 645 m** (n.s.) | 0.924 [0.878, 0.969] | 0.601 → 0.716 |
| the same, sidecar delays | 29.1 → 28.1 m (n.s.) | **671 → 676 m** (n.s.) | 0.945 [0.908, 0.982] | 0.599 → 0.680 |
| 1,620 scenes with site errors, direct | 58.1 → 54.8 m (n.s.) | 868 → 833 m (n.s.) | 0.920 [0.863, 0.979] | 0.593 → 0.658 |
| the same, sidecar delays | 59.5 → 56.8 m (n.s.) | 821 → 783 m (n.s.) | 0.951 [0.905, 0.997] | 0.534 → 0.632 |

It fails twice. The p90 error does not drop on either path. And faint calls at mid range get worse in the scenes with site
errors (sound speed, wind, node position and clock): error ratio 1.16 [1.02, 1.36] direct and 1.12 [1.02, 1.24] sidecar, with
the sidecar median going from 60 to 72 m. The typical error does fall by 5-8 %, and the curve solves 2-10 % more scenes.

**The region change alone** (today's weights and 100 µs) moves no position and raises coverage in all four sets:

| fresh seeds | coverage | change | median region radius |
|---|---|---|---|
| solver scenes, direct ingest | 0.597 → 0.682 | [+0.074, +0.097] | 26.6 → 40.1 m |
| the same, sidecar delays | 0.594 → 0.673 | [+0.068, +0.089] | 30.3 → 44.1 m |
| site errors, direct | 0.586 → 0.640 | [+0.042, +0.068] | 64.8 → 86.9 m |
| the same, sidecar delays | 0.537 → 0.615 | [+0.063, +0.092] | 55.4 → 81.0 m |

It does not meet the rule, which asked for smaller errors, and ships as a separate decision, because the old regions claimed
too much certainty. It is still well short of 95 %, and part of its gain is simply a region 35-50 % wider. With today's weights only the M factor has an effect.

**The region change alone on E8** (Rust solver, 600 fresh scenes, 474 calls fixed): coverage 0.865 → 0.888
[+0.011, +0.038]. No position moved, no fix was lost, and no call that was covered before stopped being covered. The median
region radius goes from 2.03 to 2.22 m (17 % wider on average), the 90th percentile from 37 to 55 m. Four-node networks stay
the weakest at 0.768. The sidecar's own SRP localizer does not use this solve and does not change.

**With the outlier step off**, the default since it was merged, the region change does the same. No position moved:

| fresh seeds, outlier step off | coverage | change | median region radius |
|---|---|---|---|
| 1,080 solver scenes, direct ingest | 0.532 → 0.621 | [+0.069, +0.109] | 16.9 → 22.8 m |
| the same, sidecar delays | 0.618 → 0.687 | [+0.053, +0.087] | 22.8 → 33.2 m |
| E8, 600 scenes, 447 calls fixed | 0.866 → 0.908 | [+0.025, +0.062] | 2.15 → 2.38 m |

**The curve was only rejected with the outlier step on.** With the step off there are more wrong pairs for the curve to
weaken, and the first test above, made without the step, found a clear gain. That combination with the new region has not
been scored.

Not measured: the curve on E8 (the candidate had already failed), and the curve or the 30 µs scale alone on fresh seeds. The
trial code was not kept. Fresh seeds 20000-20059 (solver scenes), 21000-21029 (site errors) E8 8200001-8200600, and for
the runs with the step off 22000-22019 and E8 8300001-8300600 are now used up.

**What would change it.** A quality measure other than Q that tells good pairs from bad ones after the outlier step. Another
curve over Q is unlikely to help.

## Outlier scale (2026-12-25)

**Acceptance rule, written before the scores.** Compared with plain least squares, on seeds that chose nothing:

1. Median and 90th-percentile position error improve over all scenes.
2. No source type, geometry, site size or clock class gets more than 10 % worse. The upper end of the 95 % interval counts,
   not only the value.
3. Scenes with honest errors only (sound speed, wind, node positions, clocks, no wrong peaks) do not get worse beyond noise:
   no slice whose whole interval lies above 1.01.
4. If nothing passes, the setting goes to 0.

**Decision: the option to leave wrong pair delays out is built, but off** (`localization_tdoa_outlier_scale_seconds` = 0;
1e-4 turns it on). It is a large gain on average, but read strictly the rule fails in a few places, listed below. Whether
to turn it on is the owner's choice.

Why it exists: the `soft_l1` loss has a scale of 1 s on residuals of microseconds, so it is plain least squares, and one
wrong cross-node peak can set the position.

How it works (`core/tdoa_outlier_refit.py`, Rust `outlier_pair_refit.rs`):

- Each pair has a limit, the root of (100 µs)² + (3σ)². σ joins its clock and correlation noise, the node position errors,
  and baseline × sound speed uncertainty. If the least-squares fix keeps every pair within its limit, it stands unchanged.
- If not, a soft fit at 1σ shows which pairs are wrong, and least squares runs again without them. Both weigh each pair by
  its whole σ. With the timing part alone, a few GPS pairs over a kilometre fixed the position exactly, path errors and
  all, and honest NTP pairs looked wrong.
- A minimum with a range is preferred: inside the range envelope, with a range σ below the range or the network's size. If
  the kept pairs have none, the solve reports their **bearing**. If even the soft fit has none, the least-squares fix stays.

**Correction.** An earlier version of this section said that without a range "the call becomes a bearing". It did not: the
refit handed on the runaway minimum, up to 9,480 km out, as a measured range. Fusion dropped it and the bearing with it.
Errors capped at 2 km hid this. The tables now count how calls end after fusion's own range check.

### Bearing or least-squares fix, when the kept pairs have no range

432 audio scenes with site errors and 270 with mixed clocks over 30 m (development seeds, before the whole-σ weights);
position / bearing / nothing:

| | site errors, direct | sidecar | mixed clocks, direct | sidecar |
|---|---|---|---|---|
| off | 291 / 19 / 122 | 294 / 37 / 101 | 250 / 18 / 2 | 246 / 23 / 1 |
| runaway handed on | 291 / 9 / 132 | 325 / 22 / 85 | 203 / 4 / 63 | 239 / 13 / 18 |
| keep the least-squares fix | 329 / 19 / 84 | 349 / 31 / 52 | 258 / 12 / 0 | 254 / 16 / 0 |
| **report the bearing** | 293 / 89 / 50 | 327 / 79 / 26 | 236 / 34 / 0 | 251 / 19 / 0 |
| calls with a bearing within 20°: off / least squares / bearing | 131 / 150 / 163 | 140 / 156 / 162 | 113 / 112 / 123 | 114 / 119 / 120 |

The bearing won: the least-squares positions kept in those calls were 200-300 m off (median).

**The same runaways exist with the setting off**: plain least squares can stop thousands of kilometres out too. In the
site-error scenes above, the same guard would cut the lost calls from 122 to 12 (direct) and from 101 to 4 (sidecar), and
raise the calls with a bearing within 20° from 131 to 166 and from 140 to 169. It is not built (TODO).

### Sound speed

The solve's speed of sound comes from a node's temperature reading if it is under five minutes old, else from
`default_temperature_c` (20 °C). With a reading the σ is 1 % (`localization_sound_speed_uncertainty_fraction`). Without one,
or with a node's fixed override, it is 2.5 % (`localization_assumed_sound_speed_uncertainty_fraction`): 13 °C off at 0.17 %
per degree, plus the wind; 3σ then reaches from -20 to 60 °C. 200 scenes of 5 points, median / p90 error:

| | off | on, 1 % | on, 2.5 % |
|---|---|---|---|
| speed 3 % off, 300 m | 9.5 / 39 m | 10.8 / 50 m | 9.5 / 39 m |
| speed 3 % off, 1 km | 27.4 / 118 m | 32.0 / 158 m | 27.4 / 118 m |
| speed 5 % off, 1 km | 44.8 / 189 m | 49.3 / 395 m | 44.8 / 189 m |
| 3 % off and 10 % wrong peaks, 1 km | 59.6 / 883 m | 34.7 / 200 m | 27.0 / 123 m |
| exact speed and 10 % wrong peaks, 1 km | 20.4 / 906 m | 0.0 / 0 m | 0.0 / 3 m |

### Fresh results: delay scenes

`scripts/measure_tdoa_outlier_scale.py`, seeds 7200-7399, 35,164 scenes: 5 point nodes or 3 tetras over 30, 100, 300 and
1,000 m; GPS, holdover, NTP and mixed clocks; sound speed (0.5 %), wind (3 m/s per axis), node position (1.5 m per axis)
and clock errors, alone and together; without and with 10 % wrong peaks. Ratios are to plain least squares, brackets are
95 % intervals, errors are capped at 2 km.

| | median | p90 | median ratio | p90 ratio | position / bearing / nothing |
|---|---|---|---|---|---|
| no wrong peaks, all | 2.7 → 2.7 m | 30 → 30 m | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 17,430 / 49 / 99, both |
| 10 % wrong peaks, all | 21.3 → 2.8 m | 2,000 → 29 m | 0.13 [0.13, 0.14] | 0.01 [0.01, 0.01] | 15,273 / 158 / 2,155 → 17,198 / 235 / 153 |
| 30 / 100 / 300 / 1,000 m | | | 0.35 / 0.16 / 0.08 / 0.05 | 0.01 / 0.01 / 0.01 / 0.02 | |
| GPS / holdover / NTP / mixed | | | 0.09 / 0.14 / 0.25 / 0.14 | 0.01 / 0.01 / 0.04 / 0.02 | |
| 5 points / 3 tetras | | | 0.21 / 0.08 | 0.02 / 0.01 | |
| 5 points over 30 m, all errors (weakest) | 12.4 → 8.3 m | 2,000 → 422 m | 0.67 [0.58, 0.78] | 0.21 [0.05, 1.00] | 689 / 21 / 86 → 653 / 89 / 54 |
| 5 points over 1 km, all errors | 81.5 → 12.9 m | 2,000 → 62 m | 0.16 [0.13, 0.19] | 0.03 [0.03, 0.03] | 675 / 14 / 110 → 780 / 15 / 4 |

With wrong peaks the bearing error falls from 2.4° to 0.4° (median) and from 15° to 3° (p90).

### Fresh results: audio scenes

`scripts/measure_pair_timing_weights.py solve`, real correlators with echoes and noise, six layouts that can change.
Position errors are over the calls that got a position both times, bearing errors over the calls reported both times.

| | position / bearing / nothing | median error | p90 error | median bearing error | coverage of the 95 % region |
|---|---|---|---|---|---|
| site errors, seeds 9500-9599, 5,400 scenes, direct | 3,542 / 347 / 1,511 → 3,524 / 1,378 / 498 | 62.7 → 45.5 m [-22, -12] | 929 → 796 m [-180, -80] | 31.8 → 27.1° [-6.5, -2.7] | 0.555 → 0.591 [+0.023, +0.05] |
| the same, sidecar | 3,547 / 532 / 1,321 → 3,795 / 1,201 / 404 | 60.9 → 41.1 m [-27, -16] | 778 → 682 m [-140, -59] | 32.0 → 26.0° [-8.6, -3.9] | 0.596 → 0.602 [-0.008, +0.02] |
| exact site, seeds 9600-9649, 2,700 scenes, direct | 1,906 / 114 / 680 → 1,995 / 393 / 312 | 30.6 → 24.4 m [-12, -3.5] | 945 → 706 m [-300, -150] | 24.2 → 16.6° [-10, -4.2] | 0.530 → 0.590 [+0.042, +0.076] |
| the same, sidecar | 1,908 / 189 / 603 → 2,106 / 329 / 265 | 30.6 → 21.9 m [-13, -5.5] | 712 → 581 m [-220, -84] | 24.4 → 18.9° [-8.1, -2.5] | 0.623 → 0.636 [-0.004, +0.032] |
| 5 points over 30 m, mixed clocks, seeds 9700-9779, 720 scenes, direct | 653 / 61 / 6 → 577 / 142 / 1 | 60.7 → 34.0 m [-41, -17] | 749 → 614 m [-210, -59] | 36.0 → 30.5° [-10, +2.1] | 0.425 → 0.491 [+0.031, +0.1] |
| the same, sidecar | 640 / 73 / 7 → 590 / 129 / 1 | 63.8 → 32.0 m [-51, -20] | 760 → 533 m [-320, -120] | 36.2 → 29.9° [-12, +2.2] | 0.435 → 0.439 [-0.035, +0.042] |

E8 (`point_network_bakeoff`, base seed 7500000, 1,543 calls): recall 0.505 → 0.529 [+0.016, +0.032], median 0.97 → 0.78 m
[-0.28, -0.12], p90 37 → 16 m [-29, -12], coverage 0.866 → 0.881.

No fix past the envelope came from the refit. The 401 (direct) and 350 (sidecar) that remain with site errors are least-squares
fixes that were the same with the setting off. 595 direct calls went from a position to a bearing; those positions were
236 m off (median), but 35 of them were within 10 m.

### Where the rule fails

`scripts/check_outlier_scale_rule.py` applies it to the audio scenes. Every call counts, a lost one at the 2 km cap.

| set | slice | ratio | limit |
|---|---|---|---|
| delay, no wrong peaks | 5 points, 300 m, all errors: p90 | 1.04 [1.00, 1.11] | 1.10 |
| audio, site errors and exact site, both paths | all scenes: p90 (does not improve; over a tenth of the calls have no usable fix either way, so both sit at the cap) | 1.00 [1.00, 1.00] | < 1 |
| audio, exact site, calls fixed both times | 5 points over 1 km: p90 | direct 0.98, up to 1.14; sidecar 0.97, up to 1.12 | 1.10 |
| E8, calls fixed both times | mixed clocks: p90 | 0.76 [0.37, 1.18] | 1.10 |
| E8 | 4 nodes: p90 | 0.76 [0.47, 1.30] | 1.10 |
| E8 | 5 nodes: p90 | 1.16 [0.62, 1.77] | 1.10 |
| E8 | two birds: p90 | 1.00 [0.77, 1.13] | 1.10 |

Everything else holds, point 3 included. The error of a call that ends as a bearing is that of its placeholder position,
which flatters it. With `--bearings-at-cap` such a call counts as lost, at the 2 km cap, and more slices fail. All of them,
on over off. A slice fails when the upper end of an interval passes 1.10, "all" when it does not improve:

| set | path | slice | median ratio | p90 ratio |
|---|---|---|---|---|
| site errors | both | all | holds | 1.00 [1.00, 1.00] |
| site errors | direct | 3 tetras over 12 m | **1.43** [1.19, 1.83] | holds |
| site errors | direct | 5 points over 30 m | **1.44** [1.00, 2.16] | holds |
| site errors | direct | mixed clocks | 1.03 [0.81, 1.39] | holds |
| site errors | direct | whistle / speech / owl | 0.96 [0.74, 1.36] / 0.90 [0.67, 1.20] / 0.87 [0.63, 1.13] | holds |
| site errors | sidecar | 3 tetras over 12 m | holds | **1.98** [1.00, 2.39] |
| exact site | both | all | holds | 1.00 [1.00, 1.00] |
| exact site | direct | 3 tetras over 12 m | 1.02 [0.66, 1.57] | 1.07 [1.00, 1.39] |
| exact site | direct | speech | 0.83 [0.54, 1.24] | holds |
| exact site | sidecar | 3 tetras over 12 m | holds | **3.07** [1.02, 3.27] (651 m → the cap) |
| mixed clocks, 5 points over 30 m | direct | all | holds | 1.10 [1.00, 1.69] |
| mixed clocks, 5 points over 30 m | direct | caw | 0.87 [0.33, 1.20] | 1.05 [1.00, 1.91] |
| mixed clocks, 5 points over 30 m | direct | chip | holds | 1.02 [0.65, 2.16] |
| mixed clocks, 5 points over 30 m | direct | impulse | 0.90 [0.62, 1.13] | 1.07 [0.73, 2.34] |
| mixed clocks, 5 points over 30 m | direct | owl | 0.54 [0.35, 1.37] | 1.00 [1.00, 1.89] |
| mixed clocks, 5 points over 30 m | direct | song | holds | **2.18** [1.00, 4.05] (917 m → the cap) |
| mixed clocks, 5 points over 30 m | direct | speech | 0.88 [0.39, 1.87] | 1.00 [1.00, 3.27] |
| mixed clocks, 5 points over 30 m | direct | whistle | 0.79 [0.41, 1.46] | 1.00 [1.00, 1.81] |
| mixed clocks, 5 points over 30 m | sidecar | all | holds | 1.00 [1.00, 1.00] |
| mixed clocks, 5 points over 30 m | sidecar | caw | holds | 1.00 [1.00, 1.83] |
| mixed clocks, 5 points over 30 m | sidecar | chip | holds | 1.00 [0.47, 1.13] |
| mixed clocks, 5 points over 30 m | sidecar | impulse | holds | 0.85 [0.29, 1.20] |
| mixed clocks, 5 points over 30 m | sidecar | owl | 0.45 [0.22, 1.26] | 1.00 [1.00, 1.87] |
| mixed clocks, 5 points over 30 m | sidecar | song | holds | 1.00 [0.77, 2.53] |
| mixed clocks, 5 points over 30 m | sidecar | speech | holds | 1.00 [0.55, 2.33] |
| mixed clocks, 5 points over 30 m | sidecar | whistle | 0.63 [0.31, 1.17] | 1.00 [1.00, 1.85] |

Bold: more than 10 % worse as measured. The others fail because the interval allows it, mostly for want of scenes: the
mixed-clock set has about 100 per source type.

An earlier round judged the rule by the error ratio (geometric mean) instead of the p90. That was chosen after seeing the
results, so it does not count.

### What it cannot do, and costs

- **Two of five nodes hearing an echo** (1 km): median 67 → 77 m, p90 480 → 477 m. Seven of the ten pairs are then wrong, and
  no fit can tell which three are right. With one such node it is 52 → 31 m, with two of six 35 → 30 m.
- **A position that becomes a bearing is a poor one.** Its median azimuth error is 40-75°, often no better than what plain
  least squares points at for the same calls. It says honestly that there is no range; it does not say where to look.
- **A wrong speed of sound** far beyond the stated 1 %: with 5 % error, 5 points over 300 m, p90 goes 65 → 96 m and 12 % of
  the fixes are lost, because good pairs then look wrong. Stating 2.5 % avoids it (65 → 65 m, none lost).
- **Regions.** The region keeps the residuals of all pairs, but only the kept ones count as information. Three tetras over
  12 m on the sidecar path still lose coverage: 0.644 → 0.584 [-0.09, -0.03]; so do 5 points over 30 m (0.523 → 0.463).
- **Lost positions.** The mixed-clock cell keeps fewer positions (653 → 577 direct, 640 → 590 sidecar), and there the p90 with
  bearings at the cap is 1.10 [1.00, 1.69] on the direct path.
- **Confidence.** The solver's fit quality uses all pairs too, so a fix with pairs left out reports a confidence near 0.
- **Solve time**, one thread, under the timing lock, median / p95 / max ms (Python). It does not block the audio path:

| | off | on |
|---|---|---|
| 5 points, no wrong peaks | 20 / 121 / 365 | 21 / 119 / 360 |
| 5 points, 10 % wrong | 24 / 99 / 154 | 29 / 99 / 163 |
| 3 tetras, no wrong peaks | 30 / 148 / 384 | 30 / 147 / 385 |
| 3 tetras, 10 % wrong | 44 / 136 / 181 | 56 / 137 / 177 |

- **Python and Rust** differ by more than 0.1 % in 60 of 1,584 test scenes where the refit acts, nearly all with NTP clocks:
  there the two least-squares solvers already stop at different points.

To repeat: `scripts/measure_tdoa_outlier_scale.py --first-seed 7200 --seeds 200 --modes refit` (`--time` for solve times);
`scripts/measure_pair_timing_weights.py solve --baseline-outlier-scale-s 0`, with `--site-errors` or `--clock gps+ntp` and a
curves file holding `{"new": {"outlier_scale_s": 1e-4}}`, then `scripts/check_outlier_scale_rule.py` on its `--json` file; E8
with `--outlier-scale-us`. The onset-cluster path always uses the defaults, so there it is off. The planar solve also has a
scale of 1 s; it was left alone because three microphones give it as many unknowns as delays, so there is no misfit to limit.

## Band floor and PHAT weighting in low-frequency noise (2026-12-25)

**Decision: the 50 Hz floor and the PHAT exponent 0.7 stay.** A flatter weighting (0.5) with a higher floor points
better on calls, above all coyotes, but worse on impulses such as gunshots, and the rule set beforehand allows no source
type to get more than 10 % worse. Tool: `scripts/measure_bearing_band.py`.

The scenes have known directions: one small tetra, or its three good microphones solved in the plane as on the live
node; sources at 15-120 m; faint, medium and strong levels; and noise shaped after eight recordings of the outdoor node
(`tests/outdoor_scene_sounds.py`): traffic about 30 dB louder at 60 Hz than at 3 kHz and coherent between microphones,
with or without wind. 30 settings (floor 50-400 Hz, exponent 0.5-1.0) were compared on development seeds. Four of
them were scored on fresh seeds, 2,430 scenes per layout. Ratios are new over old bearing error, with 95 % intervals.

| 200 Hz and 0.5, fresh seeds | median | p90 | coyote median | impulse median | impulse p90 |
|---|---|---|---|---|---|
| tetra, Python | 35.5° → 30.7° (0.86 [0.82, 0.91]) | 0.99 [0.98, 1.00] | 0.61 | **1.33** (1.8° → 2.4°) | **1.55** |
| tetra, Python solve on Rust delays | 36.0° → 30.9° (0.86 [0.81, 0.90]) | 0.99 [0.98, 1.00] | 0.60 | **1.31** (1.7° → 2.3°) | **1.30** |
| tetra, Rust SRP | 35.5° → 28.9° (0.81 [0.78, 0.88]) | 0.99 [0.98, 1.00] | 0.60 | **1.34** (3.1° → 4.1°) | **1.13** |
| three microphones, Python | 50.7° → 47.0° (0.93 [0.89, 0.97]) | 0.99 [0.98, 1.00] | 0.70 | **1.24** (8.8° → 11.0°) | 1.07 |

The other three failed the same way: 200 Hz and 0.6, 300 Hz and 0.5, 400 Hz and 0.5 each made impulses or drones 17-46 %
worse in the median on every path. On the development seeds, raising the floor alone (0.7 kept) changed the tetra's median
by -1 to +12 % and its p90 by at most 2 %; an exponent of 1.0 made the median 37-52 % worse. A p90 near 150° means the worst
tenth of the scenes points anywhere, whatever the setting: no band choice repairs a call buried in traffic noise. Low owls
and distant howls (220-450 Hz) stay near 90° median error on this 5 cm array.

**Between nodes** (324 scenes per layout, sources out to 2 km; too few to decide on). 200 Hz and 0.5 cut the median bearing
error of five point nodes over 200 m to 0.71-0.79 of today's, significantly, with position unchanged (0.93-0.99 on the
three paths). For three tetras 12 m apart nothing was significant and single source types got more than 10 % worse. A 1 km
network was not measured.

**Recordings: consistency only.** The saved live clips are mono beams, so no bearing can be solved again from them. The eight
four-channel recordings have no known direction; they show only how far the bearing jumps between neighbouring windows (329
pairs, intervals over recordings). With three microphones the median jump is 10.7° today and 8.5° with a 300 Hz floor
(change -3.6° to +3.0°). With all four it is 6.9° today, 5.9° with 300 Hz (-1.4° to +2.8°) and 8.6° with exponent 0.5
(+0.5° to +5.0°). A steady bearing can be steadily wrong: traffic is steady too.

**What would change it.** Weighting by source: 0.5 for calls, 0.7 for impulses. The band is chosen before the sound is
classified, so this needs a cue the trigger already has, such as the impulse detector's.

## What would change the verdict

- The repaired front end shipped as the band split (above); production now
  carries it, so onset clustering would have to beat 0.460 recall.
- Onset clustering is worth another look only for 3-node sites and tonal
  calls, and only after its covariance is honest: 0.38 coverage, with the
  clock and position propagation already included.
