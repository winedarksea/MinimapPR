//! Saves of one zone that were sent and not answered: each may have been carried out.

use crate::state::ZoneSpec;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct UnansweredSaves {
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
    /// The server adds only the time.
    pub fn has_sent_exactly(&self, stored: &ZoneSpec) -> bool {
        self.sent.iter().any(|sent| *sent == ZoneSpec { created_ns: sent.created_ns, ..stored.clone() })
    }

    /// Someone else may have changed the zone since, so nothing but the ID tells whose it is.
    pub fn has_sent_id(&self, zone_id: &str) -> bool {
        self.sent.iter().any(|sent| is_same_zone_id(&sent.id, zone_id))
    }
}
