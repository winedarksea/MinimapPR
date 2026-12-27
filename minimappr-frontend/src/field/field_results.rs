//! What the page lists: accepted calls, each with its source, time and the
//! listening run it belongs to. Raw classifier guesses never come here.

use std::collections::VecDeque;

use super::field_configuration::{LOCAL_DETECTION_FEED_CAPACITY, RECEIVED_DETECTION_FEED_CAPACITY};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResultSource {
    ThisPhone,
    Peer { peer_id: u32, is_host: bool, phone_number: usize },
}

impl ResultSource {
    /// Calls from peers must not push this phone's own calls out, or the
    /// other way round, so each kind has its own limit.
    fn feed_capacity(self) -> usize {
        match self {
            Self::ThisPhone => LOCAL_DETECTION_FEED_CAPACITY,
            Self::Peer { .. } => RECEIVED_DETECTION_FEED_CAPACITY,
        }
    }

    pub fn is_this_phone(self) -> bool {
        self == Self::ThisPhone
    }

    /// Read together with the time. A peer's message carries only its own
    /// sample clock, so its time here is when the call arrived.
    pub fn time_description(self) -> String {
        match self {
            Self::ThisPhone => "heard by this phone at".to_string(),
            Self::Peer { is_host: true, .. } => "received from the host at".to_string(),
            Self::Peer { is_host: false, phone_number, .. } => format!("received from phone {phone_number} at"),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FieldResult {
    pub listening_run: u32,
    pub source: ResultSource,
    /// The sender's own number for this call.
    pub sequence: u64,
    pub window_first_device_sample_index: u64,
    /// Row of the BirdNET label table; the name is looked up when shown,
    /// because a peer's call can arrive before the table has loaded.
    pub label_row: u32,
    pub score: f32,
    /// Heard (this phone) or received (a peer), see `time_description`.
    pub unix_milliseconds: f64,
}

impl FieldResult {
    fn is_same_call(&self, other: &Self) -> bool {
        self.source == other.source
            && self.sequence == other.sequence
            && self.window_first_device_sample_index == other.window_first_device_sample_index
    }
}

/// Newest first by time.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FieldResultList {
    results: VecDeque<FieldResult>,
}

impl FieldResultList {
    /// False when this call is already listed.
    pub fn insert(&mut self, result: FieldResult) -> bool {
        if self.results.iter().any(|listed| listed.is_same_call(&result)) {
            return false;
        }
        let from_this_phone = result.source.is_this_phone();
        let capacity = result.source.feed_capacity();
        let position = self
            .results
            .iter()
            .position(|listed| listed.unix_milliseconds <= result.unix_milliseconds)
            .unwrap_or(self.results.len());
        self.results.insert(position, result);
        let same_kind = |listed: &FieldResult| listed.source.is_this_phone() == from_this_phone;
        if self.results.iter().filter(|listed| same_kind(listed)).count() > capacity {
            if let Some(oldest) = self.results.iter().rposition(same_kind) {
                self.results.remove(oldest);
            }
        }
        true
    }

    pub fn of_run(&self, listening_run: u32) -> Vec<FieldResult> {
        self.results.iter().filter(|result| result.listening_run == listening_run).cloned().collect()
    }

    pub fn before_run(&self, listening_run: u32) -> Vec<FieldResult> {
        self.results.iter().filter(|result| result.listening_run < listening_run).cloned().collect()
    }

    pub fn has_received_sounds(&self, listening_run: u32) -> bool {
        self.results.iter().any(|result| !result.source.is_this_phone() && result.listening_run == listening_run)
    }

    /// Received calls are left out: one that waited in a queue is not new.
    pub fn newest_heard_by_this_phone(&self, listening_run: u32) -> Option<FieldResult> {
        self.results
            .iter()
            .find(|result| result.source.is_this_phone() && result.listening_run == listening_run)
            .cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PEER: ResultSource = ResultSource::Peer { peer_id: 7, is_host: false, phone_number: 1 };

    fn result(source: ResultSource, listening_run: u32, sequence: u64, unix_milliseconds: f64) -> FieldResult {
        FieldResult {
            listening_run,
            source,
            sequence,
            window_first_device_sample_index: sequence * 1_000,
            label_row: 3,
            score: 0.6,
            unix_milliseconds,
        }
    }

    #[test]
    fn a_new_run_has_no_newest_result_and_keeps_the_old_ones_as_previous() {
        let mut list = FieldResultList::default();
        list.insert(result(ResultSource::ThisPhone, 1, 1, 10.0));
        assert_eq!(list.newest_heard_by_this_phone(1).unwrap().sequence, 1);
        assert_eq!(list.newest_heard_by_this_phone(2), None);
        assert!(list.of_run(2).is_empty());
        assert_eq!(list.before_run(2).len(), 1);
    }

    #[test]
    fn a_late_answer_for_an_older_call_does_not_become_the_newest() {
        let mut list = FieldResultList::default();
        list.insert(result(ResultSource::ThisPhone, 1, 2, 20.0));
        list.insert(result(ResultSource::ThisPhone, 1, 1, 10.0));
        assert_eq!(list.newest_heard_by_this_phone(1).unwrap().sequence, 2);
    }

    #[test]
    fn a_received_call_is_listed_but_is_not_the_newest_heard_here() {
        let mut list = FieldResultList::default();
        list.insert(result(PEER, 1, 1, 30.0));
        assert_eq!(list.of_run(1).len(), 1);
        assert_eq!(list.newest_heard_by_this_phone(1), None);
        assert!(list.has_received_sounds(1) && !list.has_received_sounds(2));
        assert_eq!(PEER.time_description(), "received from phone 1 at");
    }

    #[test]
    fn a_call_sent_twice_is_listed_once() {
        let mut list = FieldResultList::default();
        assert!(list.insert(result(PEER, 1, 1, 30.0)));
        assert!(!list.insert(result(PEER, 1, 1, 31.0)));
    }

    #[test]
    fn a_flood_from_peers_does_not_push_out_calls_heard_here() {
        let mut list = FieldResultList::default();
        list.insert(result(ResultSource::ThisPhone, 1, 1, 1.0));
        for sequence in 0..(RECEIVED_DETECTION_FEED_CAPACITY as u64 + 20) {
            list.insert(result(PEER, 1, sequence, 100.0 + sequence as f64));
        }
        assert_eq!(list.of_run(1).len(), RECEIVED_DETECTION_FEED_CAPACITY + 1);
        assert!(list.newest_heard_by_this_phone(1).is_some());
    }
}
