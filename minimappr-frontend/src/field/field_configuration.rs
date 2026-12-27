//! Operational constants of the Field PWA (AGENTS.md: no magic numbers).

/// Device clock the core's Stage-1 and clip codec are designed for.
pub const REQUESTED_CAPTURE_SAMPLE_RATE_HZ: u32 = 48_000;
/// Clip codec decimates exactly 2:1 from this rate; other rates skip clips.
pub const CLIP_CODEC_REQUIRED_SAMPLE_RATE_HZ: u32 = 48_000;
/// Worklet chunk: 20 ms at 48 kHz, one Stage-1 hop per message.
pub const WORKLET_CHUNK_SAMPLE_COUNT: u32 = 960;

/// Starting the microphone gives up after this, so the button works again.
/// Leaves time to read and answer the browser's permission question.
pub const MICROPHONE_START_TIMEOUT_MILLISECONDS: u32 = 30_000;

/// Rolling capture buffer feeding classification windows and clips.
pub const ROLLING_BUFFER_SECONDS: f64 = 12.0;
// Window scheduling (pre-roll, 3 s window, hop) and the BirdNET resampler
// live in `minimappr_core::field_classification`, shared with the phone FFI.
/// Windows waiting for the (single) classifier; the oldest is dropped beyond.
pub const MAXIMUM_QUEUED_CLASSIFICATION_WINDOWS: usize = 2;
/// Clip cut around each classified window (plan: shared 1.0-1.5 s window).
pub const CLIP_WINDOW_SECONDS: f64 = 1.5;

pub use minimappr_core::field_classification::{BIRDNET_INPUT_SAMPLE_RATE_HZ, BIRDNET_V3_CLASSIFIER_MODEL_ID};
/// Classes reported per window.
pub const BIRDNET_TOP_CLASS_COUNT: u32 = 5;
/// Detections at or above this top score are pushed to the feed and relay.
/// Untuned for V3 (W3-birdnet-cutover re-tunes thresholds).
pub const BIRDNET_REPORT_MINIMUM_SCORE: f32 = 0.25;

/// False for NaN too, which a plain `<` test would let through.
pub fn is_reportable_score(score: f32) -> bool {
    score >= BIRDNET_REPORT_MINIMUM_SCORE
}

/// Asset URLs (same origin; the dev server mounts the gitignored model dir).
pub const WORKLET_MODULE_URL: &str = "/field-mic-worklet.js";
pub const ORT_WASM_BASE_URL: &str = "/";
pub const BIRDNET_MODEL_URL: &str = "/models/birdnet_v3/BirdNET+_V3.0_Global_12K_FP16_pruned.onnx";
pub const BIRDNET_LABELS_URL: &str = "/models/birdnet_v3/BirdNET+_V3.0_Global_12K_Labels.csv";
/// The page says so when the model takes longer than this. On a desktop it
/// takes a few seconds, on a phone's mobile data well under a minute.
pub const MODEL_LOAD_IS_SLOW_AFTER_MILLISECONDS: f64 = 30_000.0;
pub const MODEL_LOAD_CHECK_INTERVAL_MILLISECONDS: u32 = 5_000;
pub const SERVICE_WORKER_URL: &str = "/field-sw.js";
/// Relay origin; empty = the page's own origin (production: one Worker
/// serves PWA + relay; dev: field-dev-server proxies /v1/).
pub const RELAY_HTTP_BASE_URL: &str = "";

/// Relay driver timer (reconnect checks and gated flushes).
pub const RELAY_TICK_INTERVAL_MILLISECONDS: u32 = 100;
/// Peer id this page binds as host (as joiner a provisional id >= 0x8000_0000).
/// Other hosts choose their own: the phone app uses a random node id.
pub const HOST_RELAY_PEER_ID: u32 = 1;

/// Entries kept in the on-screen relay message log.
pub const RELAY_MESSAGE_LOG_CAPACITY: usize = 30;
/// Local detections kept in the shared feed.
pub const LOCAL_DETECTION_FEED_CAPACITY: usize = 50;
/// Detections from peers kept next to them.
pub const RECEIVED_DETECTION_FEED_CAPACITY: usize = 50;
/// Species scores accepted in one peer message; the app sends 5.
pub const MAXIMUM_RECEIVED_SPECIES_SCORES: usize = 32;
/// Hosting or joining gives up after this. A join takes a few round trips;
/// this allows for a slow cellular link.
pub const SESSION_ENTRY_TIMEOUT_MILLISECONDS: u32 = 20_000;
/// A joined page tells the host what it is this often, and at most this many
/// times, until the host has shown what it runs.
pub const PAGE_ANNOUNCEMENT_INTERVAL_MILLISECONDS: f64 = 5_000.0;
pub const MAXIMUM_PAGE_ANNOUNCEMENTS: u32 = 5;
/// The relay answers at once when it drops a frame; this allows for a slow
/// cellular link. After it a sent sound counts as passed on.
pub const RELAY_REFUSES_A_SOUND_WITHIN_MILLISECONDS: f64 = 5_000.0;
/// How long the relay knows a code: `JOIN_CODE_TTL_SECONDS` in
/// `field-relay-worker/wrangler.toml` (a test compares them).
pub const JOIN_CODE_LIFE_MILLISECONDS: f64 = 900_000.0;
/// Room for a code typed with spaces.
pub const JOIN_CODE_INPUT_MAXIMUM_LENGTH: u32 = 24;
