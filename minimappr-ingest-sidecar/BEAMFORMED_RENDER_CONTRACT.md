# Beamformed render contract (Rust ↔ Python)

Every classification-bound audio render steered toward a localized source follows
this contract, in both the Rust ingest sidecar (live per-node render) and the
Python fusion node (classification orchestrator, IAMF objects).
The goal is recall-biased: the classifier must receive the *complete sound
profile* of the source — beamformed where the array physics permit, omni
everywhere else. "A bit too much audio" always beats "too little".

Canonical implementations live in mirrored files; **keep them in sync**:

- Rust: [`minimappr-core/src/dsp_math.rs`](../minimappr-core/src/dsp_math.rs) (shared DSP helpers) and
  [`src/birdnet_render.rs`](src/birdnet_render.rs) (`render_band_split`)
- Python: [`minimappr/core/beamforming.py`](../minimappr/core/beamforming.py)
  (`BandSplitDasRenderer`, `raised_cosine_band_weights`)
- Reference-mic high band (§2a): Rust
  [`src/birdnet_render/high_band_reference.rs`](src/birdnet_render/high_band_reference.rs) ↔ Python
  [`minimappr/core/classifier_high_band_reference.py`](../minimappr/core/classifier_high_band_reference.py)

## 1. Steering model

Near-field point-source steering everywhere:

```
τ_m = |p_sensor_m − p_steer| / c        (min-subtracted across sensors)
```

(Python `_steering_delays_s`, Rust `steering_delays_s` in `dsp_math.rs`.)

Steer-position rule (which point to steer at), keyed on the localization's
canonical `range_projection_mode` (see `RANGE_PROJECTION_CONTRACT.md`):

- `range_refined` → steer at the solved `position_m` (`steering_model = "near_field"`).
- Range-unobservable modes (`range_asymptotic`, `range_boundary`,
  `range_bearing_projected`) → steer at `direction × projection_range_m`
  (`steering_model = "bearing_projected"`). Near-field steering converges to
  plane-wave at large r, so a single formula covers both cases — this closes the
  historical Rust plane-wave vs. Python point-source parity gap.

## 2. Band split

The physical limit: a discrete array spatially aliases above
`alias_cutoff_hz = c / (2 · max_baseline)`. Beam steering is only valid below
that cutoff; above it, steered summing scrambles the spectrum instead of
focusing it.

- Steered band: `[render_highpass_hz (default 100 Hz), alias_cutoff_hz]`.
- Omni (mean of channels) **below the highpass**, so low rumble is kept for the
  classifier rather than discarded.
- Above the alias cutoff: one reference microphone (§2a) when its flag is on;
  the mean otherwise (current default, see §2a "Rollout").
- `alias_cutoff_hz` is computed **from the actual registered sensor geometry at
  render time** (`alias_cutoff_from_positions`), never hardcoded. For the Sirith
  tetra (50 mm edges) this is ≈ 3432 Hz.
- Rust's legacy hardcoded `[1000, 3400]` band becomes an optional clamp:
  effective upper edge = `min(band_max_clamp_hz, alias_cutoff_hz)` when the
  clamp is configured.

## 2a. Reference-microphone high band

Above the alias cutoff the unsteered channel mean comb-filters: the mics hear
the source with large relative phase (up to π at the cutoff, more above it), so
the mean partially cancels high bird song (e.g. ≈ −15 dB at 5 kHz from
near-endfire on the Sirith tetra). A single microphone has no comb, so the
non-steered complement is:

```
complement(f) = (1 − r(f))·omni(f) + r(f)·ref(f)
r(f) = raised-cosine rise across render_highpass_hz ± W_lo/2   (the §3 low ramp)
```

- **Choice (steered render):** the microphone nearest the steer position
  (steering delay τ = 0; ties within 1 µs → lowest channel index). `ref(f)` is
  that mic's *phase-advanced* spectrum `S_ref(f)·exp(+j2πfτ_ref)`, i.e. the same
  time base as `steered(f)`, so the alias crossover blends in-phase signals and
  stays seamless. Geometry-only selection keeps f32 Rust and f64 Python on the
  same channel; an SNR/level pick would flip between languages on a 5 cm array
  whose channel levels are near-equal.
- **Level:** unit gain. For a coherent source the aligned mean and a single
  mic have the same amplitude, so no level matching is applied (channel gains
  are calibrated upstream). The single mic carries up to 6 dB more incoherent
  noise than the mean above the cutoff — accepted: recall beats a combed call.
- **Unsteered render** (continuous omni scan, no localization): no steer
  direction or common time base exists. The mean is coherent for *every*
  direction only while the max inter-mic phase ≤ π/2, i.e. below
  `c / (4·max_baseline)` = `alias_cutoff_hz / 2`; the crossover is a raised
  cosine centered there (width `max(400 Hz, 0.15·crossover)`), mean below,
  reference above. The reference is the channel with most energy at or above
  the crossover (ties within 0.1 % → lowest index): the least-shadowed mic for
  the high band (full-band RMS would pick the windiest mic). No geometry → the
  plain mean (cutoff unknown).
- **Flag:** Python `BandSplitRenderConfig.high_band_reference_mic_enabled`
  / `ContinuousOmniScanner(high_band_reference_mic_enabled=...)`; Rust
  `ClassifierHighBandSource::{ReferenceMicrophone, ChannelMean}` passed to
  `render_band_split_*_with_high_band_source`. Settings key
  `classifier_render_high_band_reference_mic_enabled`.
- **Rollout:** default **off** (channel mean) in both languages until the bird
  chorus gate passes with the real classifier. Trade-off measured on the
  stub-classifier onset scenes: the mean's comb also attenuates an *off-axis*
  interferer above the cutoff by a direction-dependent, accidental amount; the
  reference mic passes it at full level. In `onset_single_tetra_overlap` /
  `onset_overlap_two_species` (robin 2–2.6 kHz steered band, tanager trill
  3.6–4.8 kHz above the cutoff) the peak-picking stub then labels robin beams
  as tanager (single-tetra label accuracy 1.0 → 0.75; three-tetra
  localized-and-classified recall ≥ 0.75 → 0.5). Neither render has spatial selectivity above
  the cutoff; the reference mic gives the target's complete spectrum, the mean
  gives a direction-random comb on target and interferer alike.
- **Parity fixture:** `tests/fixtures/classifier_high_band_reference_parity_cases.json`
  (steered, kill switch, delay tie, 2-mic, unsteered), read by
  `tests/test_classifier_high_band_reference_parity.py` and
  `src/birdnet_render/high_band_reference_parity_tests.rs`; also covered by the
  `beamform-oracle` comparison (§5), whose default is the reference mic.

## 3. Crossover

Raised-cosine blend, never a hard bin swap:

```
y(f) = w(f) · steered(f) + (1 − w(f)) · omni(f)
```

- Low edge: ramp from 0→1 over `[T_lo − W_lo/2, T_lo + W_lo/2]` with
  `T_lo = render_highpass_hz = 100 Hz` (default width 100 Hz).
- High edge: ramp from 1→0 **centered at** `alias_cutoff_hz`, width
  `T_hi = max(400 Hz, 0.15 · alias_cutoff_hz)`. Centering at the cutoff is the
  recall-biased choice: half the ramp extends above the strict alias limit,
  trading a little aliased energy for continuity of the target's spectrum.
- The legacy Rust hard bin swap (`frequency_blend`) is retired; documented here
  as legacy only.

Reference weight function: `raised_cosine_band_weights(freqs, t_lo, w_lo, t_hi, w_hi)`
returning `w(f) ∈ [0, 1]`, `0.5·(1 − cos(π·x))` over each ramp.

## 4. Reference algorithm (normative)

One rFFT per channel, single inverse FFT:

1. `S_m = rfft(x_m)` for each channel m.
2. `omni(f) = mean_m S_m(f)`.
3. `steered(f) = mean_m S_m(f) · exp(+j 2π f τ_m)` — phase *advance*, matching
   Python `FrequencyDomainDelayAndSumBeamformer`.
4. `complement(f)` per §2a (`= omni(f)` with the kill switch off).
5. `y(f) = w(f)·steered(f) + (1−w(f))·complement(f)`; `y = irfft(y(f), n)`.

This is cheaper than the previous Rust live render (time-domain fractional
interpolation + separate FFT/IFFT blend pass).

## 5. Parity tolerance

Rust runs f32, Python f64. Cross-language oracle tests
(`tests/test_beamform_cross_language_parity.py` ↔ `beamform-oracle` CLI mode)
assert:

- Relative RMS error of the output waveform ≤ 1e-3.
- In-band spectral magnitude agreement within 0.5 dB.

## 6. Provenance

Renders under this contract emit:

- `render_kind = "birdnet_band_split_das"` (legacy kinds
  `birdnet_hybrid_spatial_blend` / `birdnet_omni_fallback` remain accepted by
  Python consumers during rollout).
- `effective_spatial_band` = `[low_hz, high_hz]` actually steered after clamping.
- `alias_cutoff_hz` = geometry-derived cutoff used.
- `steering_model` = `"near_field"` | `"bearing_projected"` per rule 1.

## 7. Degradation ladder

For classification of a localized event (implemented in the Python fusion
node), the live ladder is:

1. Single-node band-split beam (this contract).
2. Omni reference channel — always computed, always the selection floor: the
   beamformed candidate wins only when its classifier confidence exceeds
   omni's by the configured margin.

Not live: multi-node late fusion (per-node band-split beams classified
independently, label confidences fused by max-with-evidence). Its building
blocks remain in `core/cross_node_beamform.py`, but no production path calls
them; the orchestrator and its `cross_node_beam_*` settings were removed
because nothing used them. Design notes for whoever wires it: no cross-node
audio mixing — coherent summation is rejected on physics (meter baselines →
coherent gain only below ~tens of Hz, destroyed by ±1-sample sync error),
incoherent summation because it blends noise floors and reverberation.

## 8. Trajectory rendering headroom (design note)

The renderer primitive is `(windows, steer_position_per_block)`:
`BlockTrajectoryRenderer` (Python, `core/beamforming.py`) drives any duck-typed
beamformer with a per-block steer callback. A continuous per-track stream
(future speech-to-text feed) is the same primitive driven by a `TrackTrajectory`
— no streaming plumbing is built until needed.

Asymmetry note: IAMF *object* rendering uses MVDR with the configured
`mvdr_diagonal_loading` **without** the classifier ×10 recall widening — object
rendering wants spatial selectivity; classification wants recall.
