#![doc = include_str!("../README.md")]
// `!(a > b)` is the NaN-rejecting guard throughout (NaN fails every
// comparison, so the negation routes it to the reject branch); `partial_cmp`
// would obscure that. Small dense matrix code reads better as index loops,
// and DSP entry points mirror their Python twins' argument lists for parity.
#![allow(
    clippy::neg_cmp_op_on_partial_ord,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

// Contract: std + serde + rustfft + num-complex + nalgebra +
// levenberg-marquardt + postcard, plus base64/serde_json for the store-forward
// payload parser. No async runtime, filesystem or
// wall-clock access, so the same code runs in the native sidecar, on phones
// and in the WASM PWA. Logging is opt-in via the `tracing` feature.

// nalgebra and num-complex types appear in public signatures (sensor
// positions, covariances, spectra). Re-exported so callers use the exact
// versions this crate was built against instead of pinning their own.
pub use nalgebra;
pub use num_complex;

pub mod audio_payload;
// Use-case plan 4A: MMB3 0x0040 sample-format / 0x0080 position-fix sections (Python twin api/binary_ingest_sections.py).
pub mod binary_frame_sections;
pub mod butterworth_biquad;
// C3: inverse-variance clock weight of a cross-node pair (Python mirror core/pair_timing_uncertainty.py).
pub mod clock_pair_weight;
pub mod dsp_math;
// Lockable FFT plan cache for `&self`/`Clone` types (plan item 1.5).
pub mod fft_plan_cache;
pub mod gcc_phat;
mod gcc_phat_quality;
pub mod pair_search_window;
// Localization overhaul R0: Rust <-> Python solve-provenance + geometry-push wire types.
pub mod localization_band_policy;
pub mod localization_pair_coverage;
pub mod localization_sensor_entry;
// Localization overhaul R5: per-frame clock evidence and timestamp-step detection.
pub mod packet_frame_timing;
pub mod unusable_packet_time;
pub mod timestamp_step_detector;
// Owner decision 2026-11-25: step re-anchor and drift slew of a node's buffer timeline.
pub mod timeline_discipline;
// Use-case plan 4F: fitted-rate buffer timeline (sample index <-> packet time).
pub mod sample_timeline_mapping;
pub mod timeline_rate_fit;
pub mod range_projection;
// Wave 4J: the single sound-speed model (Python mirror core/sound_speed.py).
pub mod sound_speed;
// Per-node air temperature override for a solve (Python mirror core/node_temperature_override.py).
pub mod node_temperature_override;
// Event span / coverage cap / same-event window derived from node geometry.
pub mod localization_event_timing;
// Localization overhaul R2: Python-identical site ENU projection + sensor rotation.
pub mod sensor_world_position;
pub mod site_frame_projection;
pub mod sensor_stream_buffer;
pub mod sirith_array_geometry;
pub mod srp_layout;
pub mod srp_phat;
// C2: three point nodes, height-constrained horizontal outcome.
pub mod height_constrained;
// Owner decision: a stated node position accuracy widens the solve error.
pub(crate) mod tdoa_clock_correlation_covariance;
pub(crate) mod tdoa_node_position_covariance;
pub(crate) mod tdoa_plane_mirror_covariance;
// Use-case plan 4E: f32le / pcm16le / packed pcm24le codec with TPDF dither (Python twin utils/pcm_sample_codec.py).
pub mod pcm_sample_codec;
// W2-core-codec-proto
pub mod clip_codec;
#[cfg(feature = "field-mode")]
pub mod protocol;
#[cfg(feature = "session-crypto")]
pub mod session_crypto;
pub mod stage1;
// Use-case plan 0A: detector families, per-family policy, score pooling, clip kinds.
pub mod detector_families;
// Field app skeleton A: trigger → classification windows + BirdNET resampler (PWA + phone FFI).
#[cfg(feature = "field-mode")]
pub mod field_classification;
// Field app usable M1: classifier routing schema v1 mirror + phone chain.
#[cfg(feature = "field-mode")]
pub mod classifier_chain;
// W2-core-solver
pub mod tdoa_solver;
// W2-core-sync: chirp sync, clock model, acoustic islands, layout + GPS anchor.
#[cfg(feature = "field-mode")]
pub mod layout;
#[cfg(feature = "field-mode")]
pub mod sync;
// W3-mesh-sim: sans-IO node/host state machines.
#[cfg(feature = "field-mode")]
pub mod mesh;
// W4-port-server-track (S2): onset-frame SRP clustering + echo checks.
#[cfg(feature = "field-mode")]
pub mod onset_clustering;
// W4-port-server-track: perched tracker + species log-odds (S3), bird entities (S6).
#[cfg(feature = "field-mode")]
pub mod wildlife_tracking;
#[cfg(feature = "field-mode")]
pub mod bird_entity;
// Recording objects R16: Rust port of the offline LCMV object extractor (parity with minimappr/object_render).
#[cfg(feature = "field-mode")]
pub mod object_render;
