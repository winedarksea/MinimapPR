# minimappr-core

Sans-IO acoustic localization building blocks: GCC-PHAT and SRP-PHAT time
difference of arrival (TDOA), a Cartesian TDOA/DOA solver, clock and timeline
discipline for networked sensors, and Stage-1 sound-event detection.

The crate is the shared core of [MinimapPR](https://github.com/winedarksea/MinimapPR),
a real-time acoustic localization system. It runs in MinimapPR's native ingest
service, on Android and iOS phones, and in a WASM web app. It is written for
that system first, but the DSP and localization layers do not depend on it.

## What "sans-IO" means here

The crate has no async runtime, no filesystem access and no wall clock. Time,
randomness and audio are passed in by the caller, and results are returned as
plain values. That keeps it deterministic under test and lets the same code
build for:

- native hosts (Linux, macOS, Windows)
- `wasm32-unknown-unknown`
- `aarch64-linux-android`
- `aarch64-apple-ios`

## Module map

**Signal / DSP**
- `gcc_phat`: GCC-PHAT pair delay with sub-sample peak interpolation; `gcc_phat_banded` limits the band (needed once the spatial-alias frequency c/(2·d_max) falls below Nyquist: about 2 cm spacing at 16 kHz; full-band PHAT then aliases).
- `srp_phat`: steered-response-power direction search.
- `butterworth_biquad`, `dsp_math`: filters and numeric helpers.

**Localization**
- `tdoa_solver`: Cartesian TDOA and joint TDOA+DOA solve (closed-form seed, Levenberg-Marquardt refine).
- `srp_layout`: SRP-PHAT over arbitrary node layouts (arrays plus single-mic nodes tens of metres apart).
- `height_constrained`: horizontal solve from three point nodes.
- `tdoa_clock_correlation_covariance`, `tdoa_node_position_covariance`,
  `tdoa_plane_mirror_covariance`: error models for a solve.
- `range_projection`, `sound_speed`: range handling and the sound-speed model.

**Timing**
- `sensor_stream_buffer`: per-node sample buffers on a shared timeline.
- `timeline_discipline`, `timeline_rate_fit`, `sample_timeline_mapping`:
  clock re-anchoring, drift slewing and sample-index/packet-time mapping.
- `packet_frame_timing`, `timestamp_step_detector`, `clock_pair_weight`:
  per-frame clock evidence and the weight of a cross-node pair.

**Detection**
- `stage1`: cheap always-on activity trigger relative to the noise floor, with note-onset marks.
- `detector_families`: detector families, per-family policy and score pooling.

**Phone mesh (acoustic clock sync and layout; `field-mode` feature)**
- `sync`, `layout`, `mesh`: acoustic clock sync, array layout and the node/host state machines.
- `protocol`, `session_crypto`, `clip_codec`: message framing, sealing and FLAC clips.

**MinimapPR-specific**
- `sirith_array_geometry`, `audio_payload`, `binary_frame_sections`: reference
  hardware geometry and the sensor nodes' wire formats.
- `onset_clustering`, `wildlife_tracking`, `bird_entity`, `classifier_chain`,
  `object_render`, `field_classification` (`field-mode` feature):
  multi-source localization, tracking, classifier routing and object
  extraction that mirror the MinimapPR server.

## Features

| Feature | Default | Adds |
|---|---|---|
| `field-mode` | on | The phone-mesh and MinimapPR application modules: `sync`, `layout`, `mesh`, `protocol`, `onset_clustering`, `wildlife_tracking`, `bird_entity`, `classifier_chain`, `object_render`, `field_classification`. |
| `flac-codec` | on | Pure-Rust FLAC encode/decode for clips (`clip_codec`). |
| `session-crypto` | on | XChaCha20-Poly1305 sealing and SPAKE2 join codes (`session_crypto`); implies `field-mode`. |
| `tracing` | off | `sensor_stream_buffer` re-anchor warnings through the `tracing` crate. |

`default-features = false` gives a localization-only build: GCC-PHAT and
SRP-PHAT, the TDOA solver, timelines and clock handling, Stage-1 detection
and the wire decoders, without the field-mode modules, the FLAC codec or the
crypto dependencies:

```toml
minimappr-core = { version = "0.3", default-features = false }
```

The DSP and localization layers always depend on `rustfft`, `num-complex`,
`nalgebra`, `levenberg-marquardt`, `serde`, `serde_json`, `base64` and `postcard`.

`nalgebra` and `num-complex` types appear in the public API (sensor positions
and covariances in nalgebra; complex types from num-complex in some modules
such as `object_render`). Use the re-exports `minimappr_core::nalgebra` and
`minimappr_core::num_complex` so your types match the versions the crate was
built against.

## Example

Recover a known delay between two channels with GCC-PHAT:

```rust
use minimappr_core::gcc_phat::gcc_phat;

// Deterministic broadband test signal (a small LCG, no extra dependencies).
let mut state: u32 = 12345;
let signal: Vec<f32> = (0..1030)
    .map(|_| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    })
    .collect();

let sample_rate_hz = 16_000;
let true_delay_samples = 3;
let ch1 = &signal[..1024];
let ch2 = &signal[true_delay_samples..1024 + true_delay_samples];

let result = gcc_phat(ch1, ch2, sample_rate_hz, 8);
assert!((result.delay_samples - true_delay_samples as f32).abs() < 0.25);
assert!(result.confidence > 0.6);
println!("delay = {:.2} samples ({:.1} us)", result.delay_samples, result.lag_seconds * 1e6);
```

## Migrating to 0.3.0

0.3.0 batches every breaking change since 0.2.1:

- **`#[non_exhaustive]`** on `SrpPhatConfig`, `SrpPhatLocalization`,
  `SrpPhatEvaluation`, `CartesianTdoaSolveRequest`, `JointSolverConfig` and
  `TdoaSolverError`. Struct literals (even with `..Default::default()`) no
  longer compile outside the crate; start from a default or constructor and
  assign fields. Matches on `TdoaSolverError` need a wildcard arm.

  | Type | Build it with |
  |---|---|
  | `SrpPhatConfig`, `JointSolverConfig` | `T::default()`, then assign fields |
  | `CartesianTdoaSolveRequest` | `with_defaults(...)` (required inputs), then assign optional fields |
  | `SrpPhatLocalization` | `SrpPhatLocalization::without_fix(attempted, resolved, sound_speed)`, then assign fields |
  | `SrpPhatEvaluation` | `SrpPhatEvaluation::new(localization, pair_tdoas)` |

  ```rust
  use minimappr_core::srp_phat::SrpPhatConfig;

  // 0.2: SrpPhatConfig { interp_factor: 8, ..SrpPhatConfig::default() }
  let mut config = SrpPhatConfig::default();
  config.interp_factor = 8;
  ```
- **New public config fields.** `LocalizationBandPolicy` and `PairFrontEnd`
  gain `phase_slope_max_tau_s`, and `OnsetClusteringConfig` gains
  `compact_array_max_aperture_m`. The defaults keep the 0.2 behaviour.
  Exhaustive struct literals must add the field; for
  `LocalizationBandPolicy` and `OnsetClusteringConfig`,
  `..Default::default()` also works.
- **`onset_clustering::srp_grid::LagCache` is no longer `UnwindSafe`**: it can
  now borrow its lag tables mutably. Wrap it in `AssertUnwindSafe` to move it
  into `catch_unwind`, and discard the tables if the closure panics.
- **Typed SRP-PHAT degradation reasons.** `srp_phat::SrpPhatDegradation`
  (`as_str()`, `FromStr`, `ALL`) names every `srp_phat_degraded_*` outcome,
  and `SrpPhatLocalization::degradation()` parses `resolved_algorithm` into
  it. `resolved_algorithm` stays a `String` with the same values, so JSON is
  unchanged. `srp_phat::SRP_PHAT_ALGORITHM` is the success value
  (`"srp_phat"`). The enum is deliberately exhaustive: a new reason is a
  breaking change.
- **New `Default` impls**: `LevenbergMarquardtSettings`, `TrfSettings`,
  `HeightConstrainedSolverConfig`, `ContinuousSourceCadenceConfig`,
  `SessionChirpSettings`, `SessionSettings` and the onset-clustering
  `GroundPriorSettings`, `NodeShellSettings`, `SpatialGridSettings`,
  `PeakPickingSettings` (the last four also gain `from_config`).
- **Narrower public surface.** Now crate-private: the solver internals
  `tdoa_solver::{spatial_constraint_terms, robust_linear_algebra,
  bounded_scalar_minimizer, radial_range_refinement,
  cartesian_initial_positions}`, the modules `tdoa_clock_correlation_covariance`,
  `tdoa_node_position_covariance` and `tdoa_plane_mirror_covariance`
  (`SensorNodePositionStd` stays reachable as `srp_phat::SensorNodePositionStd`),
  and `dsp_math::{dot3, sub3}`. `tdoa_solver::vector3_from_slice` was removed.
- **New default-on `field-mode` feature.** `sync`, `layout`, `mesh`,
  `protocol`, `onset_clustering`, `wildlife_tracking`, `bird_entity`,
  `classifier_chain`, `object_render` and `field_classification` now need it.
  Default builds are unaffected; `default-features = false` users who use these
  modules must add `features = ["field-mode"]`.
- **Additions** (not breaking): reusable scratch and plan caches for hot
  loops: `gcc_phat::GccPhatWorkspace`, `srp_phat::SrpPhatGeometryCache` (with
  `estimate_tetrahedral_steering_with_geometry_cache`),
  `onset_clustering::OnsetClusteringGeometryCache` (with the
  `*_with_cache` entry points) and `fft_plan_cache::FftPlanCache`.

## Stability

The crate is 0.x and follows Cargo's SemVer rules for 0.x: breaking changes
can land in any minor version (0.2 → 0.3), patch releases (0.2.1 → 0.2.2) do
not break. Pin a minor version (`minimappr-core = "0.3"`).

## License

MIT. See [LICENSE](https://github.com/winedarksea/MinimapPR/blob/main/minimappr-core/LICENSE). The rest of the MinimapPR repository is GPL-3.0;
only this crate is MIT.
