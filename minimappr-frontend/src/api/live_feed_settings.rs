//! Timings and list sizes of the shared feeds.

pub const POLL_INTERVAL_MS: u32 = 3_000;
/// Longer than a busy server needs, short enough that a hung request soon shows as a failure.
pub const FEED_REQUEST_TIMEOUT_MS: u32 = 10_000;
/// For the counts of the Analysis pages. A year of calls takes 8 s on a fast PC, and a site's server is slower.
pub const ANALYSIS_REQUEST_TIMEOUT_MS: u32 = 60_000;

pub const NODE_LIST_LIMIT: usize = 500;
pub const TRACK_LIST_LIMIT: usize = 100;
/// Each open alert is a card that needs a decision; the views say so when there are more.
pub const OPEN_ALERT_LIST_LIMIT: usize = 100;
pub const HANDLED_ALERT_LIST_LIMIT: usize = 50;
