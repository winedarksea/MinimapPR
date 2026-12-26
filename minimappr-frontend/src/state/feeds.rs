use super::MAX_FEED_LEN;
use leptos::prelude::*;
use std::collections::VecDeque;

#[derive(Clone, Debug, PartialEq)]
pub struct RfEmitterEstimate {
    pub emitter_id: String,
    pub rssi_dbm: f64,
    pub lat: Option<f64>,
    pub lon: Option<f64>,
    pub drone_likelihood: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RfSpectrumFrame {
    pub device_id: String,
    pub center_mhz: f64,
    pub bins: Vec<f64>,
    pub emitters: Vec<RfEmitterEstimate>,
    pub updated_ns: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SeismicTrace {
    pub device_id: String,
    pub samples: Vec<f64>,
    pub peak_velocity_mms: f64,
    pub event_count: u32,
    pub updated_ns: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptLine {
    pub line_id: String,
    pub device_id: String,
    pub text: String,
    pub confidence: f64,
    pub timestamp_ns: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AcousticMapSample {
    pub lat: f64,
    pub lon: f64,
    pub value: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AcousticMapLayer {
    pub layer_id: String,
    pub data_type: String,
    pub time_window: String,
    pub storey: Option<String>,
    pub bounds: Vec<Vec<f64>>,
    pub samples: Vec<AcousticMapSample>,
    pub updated_ns: i64,
}

#[derive(Clone)]
pub struct ModalityFeeds {
    pub rf_spectra: RwSignal<Vec<RfSpectrumFrame>>,
    pub seismic_traces: RwSignal<Vec<SeismicTrace>>,
    pub speech_lines: RwSignal<VecDeque<TranscriptLine>>,
    pub acoustic_maps: RwSignal<Vec<AcousticMapLayer>>,
}

impl ModalityFeeds {
    pub fn new() -> Self {
        Self {
            rf_spectra: RwSignal::new(vec![]),
            seismic_traces: RwSignal::new(vec![]),
            speech_lines: RwSignal::new(VecDeque::new()),
            acoustic_maps: RwSignal::new(vec![]),
        }
    }
}

/// Show a polled answer (newest first) in place of the feed.
pub fn replace_feed<T>(feed: &mut VecDeque<T>, newest_first: Vec<T>) {
    *feed = newest_first.into();
    feed.truncate(MAX_FEED_LEN);
}

/// Put a live event on top. A record that is reported again replaces its earlier
/// row, so an id occurs once and rows can be keyed by it.
pub fn upsert_newest<T>(feed: &mut VecDeque<T>, item: T, id_of: impl Fn(&T) -> &str) {
    // An alert from a handler without a row id has an empty id: those are not one record.
    if !id_of(&item).is_empty() {
        feed.retain(|existing| id_of(existing) != id_of(&item));
    }
    feed.push_front(item);
    feed.truncate(MAX_FEED_LEN);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn upsert(feed: &mut VecDeque<(&'static str, i32)>, item: (&'static str, i32)) {
        upsert_newest(feed, item, |item| item.0);
    }

    #[test]
    fn a_record_reported_again_replaces_its_row() {
        let mut feed = VecDeque::new();
        for item in [("a", 1), ("b", 1), ("a", 2)] {
            upsert(&mut feed, item);
        }
        assert_eq!(feed, [("a", 2), ("b", 1)]);
    }

    #[test]
    fn items_without_an_id_are_all_kept_and_the_oldest_drops_out() {
        let mut feed = VecDeque::from([("old", 0)]);
        for index in 0..MAX_FEED_LEN as i32 {
            upsert(&mut feed, ("", index));
        }
        assert_eq!(feed.len(), MAX_FEED_LEN);
        assert!(feed.iter().all(|item| item.0.is_empty()));
    }

    #[test]
    fn a_long_answer_keeps_its_newest_items() {
        let mut feed = VecDeque::from([7]);
        replace_feed(&mut feed, (0..MAX_FEED_LEN + 5).collect());
        assert_eq!((feed.len(), feed[0]), (MAX_FEED_LEN, 0));
    }
}
