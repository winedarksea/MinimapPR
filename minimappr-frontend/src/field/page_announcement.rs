//! When a joined page tells the host that it is this page (see
//! `announce_this_page`): on joining, and again while the host has not shown
//! what it runs, because either message may be lost. Only the joiner repeats
//! and only the host answers, so the two cannot keep each other talking.

use super::field_configuration::{MAXIMUM_PAGE_ANNOUNCEMENTS, PAGE_ANNOUNCEMENT_INTERVAL_MILLISECONDS};

#[derive(Debug, Default)]
pub struct HostAnnouncements {
    sent_count: u32,
    last_sent_milliseconds: f64,
}

impl HostAnnouncements {
    /// True when one is to be sent now. `awaits_host`: the host can be reached
    /// and its program is not known; when that ends, the count starts over.
    pub fn take_due(&mut self, awaits_host: bool, now_milliseconds: f64) -> bool {
        if !awaits_host {
            *self = Self::default();
            return false;
        }
        // The absolute value: the phone's clock may be set back meanwhile.
        let waited = (now_milliseconds - self.last_sent_milliseconds).abs();
        let is_due = self.sent_count == 0
            || (self.sent_count < MAXIMUM_PAGE_ANNOUNCEMENTS && waited >= PAGE_ANNOUNCEMENT_INTERVAL_MILLISECONDS);
        if is_due {
            self.sent_count += 1;
            self.last_sent_milliseconds = now_milliseconds;
        }
        is_due
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeats_a_few_times_while_the_host_is_silent_and_stops_once_it_is_known() {
        let mut announcements = HostAnnouncements::default();
        assert!(!announcements.take_due(false, 0.0));
        assert!(announcements.take_due(true, 1_000.0));
        assert!(!announcements.take_due(true, 1_100.0));
        assert!(announcements.take_due(true, 1_000.0 + PAGE_ANNOUNCEMENT_INTERVAL_MILLISECONDS));
        let sent_later = (2..100).filter(|step| announcements.take_due(true, 1_000.0 + f64::from(*step) * PAGE_ANNOUNCEMENT_INTERVAL_MILLISECONDS));
        assert_eq!(sent_later.count() as u32, MAXIMUM_PAGE_ANNOUNCEMENTS - 2);
        assert!(!announcements.take_due(false, 0.0));
        assert!(announcements.take_due(true, 0.0), "a new contact starts over");
    }
}
