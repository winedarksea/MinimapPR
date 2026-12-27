//! How long ago a listed sound was heard or received. Both times are this
//! phone's own, so "in the future" can only mean that its clock was changed.

use crate::event_text::age_text;

const NANOSECONDS_PER_MILLISECOND: f64 = 1_000_000.0;
/// A clock correction this small is not worth a word.
const CLOCK_SET_BACK_TOLERANCE_MILLISECONDS: f64 = 5_000.0;

pub fn own_clock_age_text(event_unix_milliseconds: f64, now_unix_milliseconds: f64) -> String {
    if event_unix_milliseconds - now_unix_milliseconds > CLOCK_SET_BACK_TOLERANCE_MILLISECONDS {
        return "earlier. This phone's clock was set back since, so how long ago is not known.".to_string();
    }
    age_text(Some((event_unix_milliseconds * NANOSECONDS_PER_MILLISECOND) as i64), now_unix_milliseconds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clock_that_was_set_back_is_said_so_and_a_small_correction_is_not() {
        const HEARD_AT: f64 = 1_798_000_000_000.0;
        assert_eq!(own_clock_age_text(HEARD_AT, HEARD_AT + 30_000.0), "30 s ago");
        assert_eq!(own_clock_age_text(HEARD_AT, HEARD_AT - 1_000.0), "just now");
        let set_back = own_clock_age_text(HEARD_AT, HEARD_AT - 3_600_000.0);
        assert!(set_back.contains("clock was set back") && !set_back.contains("ahead"), "{set_back}");
    }
}
