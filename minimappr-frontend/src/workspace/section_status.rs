//! What a list on the live map page may say about itself: "none" only after its
//! feed answered, and never as if current when the feed has stopped answering.

use crate::event_text::duration_text;
use crate::state::feed_health::FeedAvailability;

#[derive(Clone, Debug, PartialEq)]
pub enum SectionStatus {
    Loading,
    /// Never loaded, and nothing arrived live either.
    Failed { reason: String },
    /// The feed answered: there are none.
    Empty,
    HasItems,
    /// The items, or the "none", are those of the last answer.
    NotUpdating { reason: String },
}

impl SectionStatus {
    pub fn new(availability: &FeedAvailability, item_count: usize) -> Self {
        match (availability, item_count) {
            (FeedAvailability::Loading, 0) => Self::Loading,
            (FeedAvailability::Failed { reason }, 0) => Self::Failed { reason: reason.clone() },
            (FeedAvailability::Current, 0) => Self::Empty,
            // Live events may bring items before the first answer.
            (FeedAvailability::Loading | FeedAvailability::Current, _) => Self::HasItems,
            (FeedAvailability::Failed { reason } | FeedAvailability::Stale { reason }, _) => {
                Self::NotUpdating { reason: reason.clone() }
            }
        }
    }

    /// Replaces the count in the heading; `None` when there are items to count.
    pub fn heading_text(&self, item_count: usize) -> Option<&'static str> {
        match self {
            Self::Loading => Some("Loading…"),
            Self::Failed { .. } => Some("Not loaded"),
            Self::Empty => Some("None"),
            Self::NotUpdating { .. } if item_count == 0 => Some("None at last update"),
            Self::HasItems | Self::NotUpdating { .. } => None,
        }
    }

    /// The panels write "No …" for an empty list, so without items they may be
    /// shown only when that is known to be true.
    pub fn may_show_body(&self, item_count: usize) -> bool {
        item_count > 0 || *self == Self::Empty
    }

    /// `data_age_seconds`: since the last answer, `None` when there was none.
    pub fn notice_text(&self, data_age_seconds: Option<f64>) -> Option<String> {
        match (self, data_age_seconds) {
            (Self::Failed { reason }, _) => Some(format!("Could not be loaded ({reason}). Trying again.")),
            (Self::NotUpdating { reason }, Some(age)) => {
                Some(format!("Not updating. Last loaded {} ago ({reason}).", duration_text(age)))
            }
            (Self::NotUpdating { reason }, None) => {
                Some(format!("Not updating. Only what arrived live is shown; the rest could not be loaded ({reason})."))
            }
            (Self::Loading | Self::Empty | Self::HasItems, _) => None,
        }
    }
}

/// `None` when the answer could be read whole.
pub fn unreadable_records_text(unreadable_record_count: usize) -> Option<String> {
    match unreadable_record_count {
        0 => None,
        1 => Some("1 record could not be read and is missing here.".to_string()),
        count => Some(format!("{count} records could not be read and are missing here.")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failure() -> String {
        "HTTP 503".to_string()
    }

    #[test]
    fn none_is_said_only_after_an_answer() {
        let heading = |availability: FeedAvailability| SectionStatus::new(&availability, 0).heading_text(0);
        assert_eq!(heading(FeedAvailability::Current), Some("None"));
        assert_eq!(heading(FeedAvailability::Loading), Some("Loading…"));
        assert_eq!(heading(FeedAvailability::Failed { reason: failure() }), Some("Not loaded"));
        assert_eq!(heading(FeedAvailability::Stale { reason: failure() }), Some("None at last update"));
    }

    #[test]
    fn an_empty_panel_is_shown_only_when_it_is_known_to_be_empty() {
        let may_show = |availability: FeedAvailability, count| {
            SectionStatus::new(&availability, count).may_show_body(count)
        };
        assert!(may_show(FeedAvailability::Current, 0));
        assert!(!may_show(FeedAvailability::Loading, 0));
        assert!(!may_show(FeedAvailability::Failed { reason: failure() }, 0));
        assert!(!may_show(FeedAvailability::Stale { reason: failure() }, 0));
        assert!(may_show(FeedAvailability::Failed { reason: failure() }, 2), "live items stay visible");
    }

    #[test]
    fn a_failed_feed_tells_the_reason_and_the_age_of_what_is_shown() {
        let stale = SectionStatus::new(&FeedAvailability::Stale { reason: failure() }, 3);
        assert_eq!(stale.notice_text(Some(41.0)).unwrap(), "Not updating. Last loaded 41 s ago (HTTP 503).");
        assert_eq!(stale.heading_text(3), None);
        let live_only = SectionStatus::new(&FeedAvailability::Failed { reason: failure() }, 1);
        assert!(live_only.notice_text(None).unwrap().contains("Only what arrived live"));
        assert_eq!(SectionStatus::HasItems.notice_text(Some(3.0)), None);
    }
}
