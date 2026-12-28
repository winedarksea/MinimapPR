//! How long the host's join code has been out, told without trusting the time
//! of day: a phone's clock may be minutes off, so the relay's expiry time
//! cannot be compared with it. The code's age since it arrived can.
//!
//! Neither clock of a browser is right alone. The page's own clock
//! (`performance.now`) never jumps but may stand still while the device
//! sleeps. The time of day runs on in sleep but may be set. So the age grows
//! step by step by the larger of the two. A clock set forward while a code is
//! out ends it early, which costs one tap; a dead code is never kept.

use super::field_configuration::JOIN_CODE_LIFE_MILLISECONDS;

/// Shorter steps would add up the rounding of the two clocks.
const SHORTEST_STEP_MILLISECONDS: f64 = 1_000.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrowserClocks {
    pub page_clock_milliseconds: f64,
    pub time_of_day_milliseconds: f64,
}

#[derive(Debug)]
pub struct JoinCodeLife {
    age_milliseconds: f64,
    last_step: BrowserClocks,
}

impl JoinCodeLife {
    pub fn starting(now: BrowserClocks) -> Self {
        Self { age_milliseconds: 0.0, last_step: now }
    }

    /// To be called often; true once the relay no longer knows the code.
    pub fn has_run_out(&mut self, now: BrowserClocks) -> bool {
        let page_clock_step = now.page_clock_milliseconds - self.last_step.page_clock_milliseconds;
        let time_of_day_step = now.time_of_day_milliseconds - self.last_step.time_of_day_milliseconds;
        if page_clock_step >= SHORTEST_STEP_MILLISECONDS || time_of_day_step.abs() >= SHORTEST_STEP_MILLISECONDS {
            self.age_milliseconds += page_clock_step.max(time_of_day_step);
            self.last_step = now;
        }
        self.age_milliseconds >= JOIN_CODE_LIFE_MILLISECONDS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINUTE: f64 = 60_000.0;
    const RELAY_CONFIGURATION: &str = include_str!("../../../field-relay-worker/wrangler.toml");

    const fn clocks(page_clock_milliseconds: f64, time_of_day_milliseconds: f64) -> BrowserClocks {
        BrowserClocks { page_clock_milliseconds, time_of_day_milliseconds }
    }

    #[test]
    fn the_life_of_a_code_is_the_relays() {
        let seconds = JOIN_CODE_LIFE_MILLISECONDS / 1_000.0;
        assert!(RELAY_CONFIGURATION.contains(&format!("JOIN_CODE_TTL_SECONDS = \"{seconds}\"")));
    }

    #[test]
    fn a_wrong_clock_changes_nothing_and_short_steps_add_nothing() {
        for time_of_day in [0.0, 14.0 * MINUTE, 1.0e12] {
            let mut life = JoinCodeLife::starting(clocks(0.0, time_of_day));
            for step in 1..8_900 {
                // The two clocks never agree to the millisecond.
                let elapsed = f64::from(step) * 100.0;
                assert!(!life.has_run_out(clocks(elapsed - 0.9, time_of_day + elapsed)), "{elapsed}");
            }
            assert!(life.has_run_out(clocks(JOIN_CODE_LIFE_MILLISECONDS, time_of_day + JOIN_CODE_LIFE_MILLISECONDS)));
        }
    }

    #[test]
    fn sleep_counts_although_the_page_clock_stood_still_also_after_the_clock_was_set_back() {
        let mut life = JoinCodeLife::starting(clocks(0.0, 100.0 * MINUTE));
        assert!(!life.has_run_out(clocks(MINUTE, 41.0 * MINUTE)), "set back by an hour");
        assert!(!life.has_run_out(clocks(MINUTE, 54.0 * MINUTE)), "1 minute awake, 13 asleep");
        assert!(life.has_run_out(clocks(MINUTE, 55.5 * MINUTE)));
    }
}
