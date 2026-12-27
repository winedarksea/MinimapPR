//! Saves of one zone that were sent and not answered: each may have been carried out.

use crate::state::ZoneSpec;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct UnansweredSaves {
    /// Also the one whose answer is awaited now.
    pub sent: Vec<ZoneSpec>,
    /// For a new zone: as a list of the stored zones showed it since. Without that, one that was
    /// deleted meanwhile cannot be told from one that never was stored.
    pub seen_stored: Option<ZoneSpec>,
}

/// Rules and camera settings compare ids without regard to case.
pub fn is_same_zone_id(one: &str, other: &str) -> bool {
    one.trim().eq_ignore_ascii_case(other.trim())
}

impl UnansweredSaves {
    /// How the line about a further attempt begins that certainly stored nothing.
    pub fn not_saved(&self) -> &'static str {
        if self.sent.is_empty() {
            "Not saved"
        } else {
            "Not saved again, and it is not known whether the earlier attempt was saved"
        }
    }

    /// The server refused what was sent last. What was seen stays known only as far as an
    /// attempt that is left can have stored it.
    pub fn forget_last_sent(&mut self) {
        self.sent.pop();
        self.seen_stored = self.seen_stored.take().filter(|seen| self.has_sent_id(&seen.id));
    }

    /// The server adds only the time.
    pub fn has_sent_exactly(&self, stored: &ZoneSpec) -> bool {
        self.sent.iter().any(|sent| *sent == ZoneSpec { created_ns: sent.created_ns, ..stored.clone() })
    }

    /// Someone else may have changed the zone since, so nothing but the ID tells whose it is.
    pub fn has_sent_id(&self, zone_id: &str) -> bool {
        self.sent.iter().any(|sent| is_same_zone_id(&sent.id, zone_id))
    }
}
