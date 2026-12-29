//! Packet times that cannot be stored (Python: `core/unusable_packet_time.py`).
//!
//! A node sends its times as unsigned 64-bit nanoseconds; one that took a date
//! before 1970 from a bad NTP reply sends values over 63 bits, while calling
//! its clock disciplined. SQLite cannot hold them, so such a frame counts as
//! carrying no time and a free-running clock. Its audio is good and is kept.

/// SQLite integers are signed 64-bit.
pub const LARGEST_STORABLE_TIME_NS: u64 = i64::MAX as u64;

/// The first of a frame's times that cannot be stored; `None` = all usable.
pub fn first_unusable_time_ns(frame_times_ns: impl IntoIterator<Item = u64>) -> Option<u64> {
    frame_times_ns
        .into_iter()
        .find(|time_ns| *time_ns > LARGEST_STORABLE_TIME_NS)
}
