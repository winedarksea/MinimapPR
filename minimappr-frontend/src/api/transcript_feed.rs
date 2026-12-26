//! Transcript lines of the live map page: the polled list and the live events.
//! Polled like the other feeds, or a dropped socket would leave old lines that
//! look current.

use super::feed_records::read_records;
use super::polling::refresh_feed;
use crate::state::{upsert_newest, AppState, PolledFeed, TranscriptLine, MAX_FEED_LEN};
use leptos::prelude::*;
use serde::Deserialize;
use std::collections::VecDeque;

#[derive(Clone, Debug, Deserialize)]
struct TranscriptResponse {
    id: String,
    node_id: Option<String>,
    end_ns: i64,
    text: String,
    trigger_confidence: Option<f64>,
}

impl From<TranscriptResponse> for TranscriptLine {
    fn from(transcript: TranscriptResponse) -> Self {
        Self {
            line_id: transcript.id,
            device_id: transcript.node_id.unwrap_or_default(),
            text: transcript.text,
            confidence: transcript.trigger_confidence.unwrap_or(0.0),
            timestamp_ns: transcript.end_ns,
        }
    }
}

pub(crate) fn upsert_transcript_line(state: &AppState, line: TranscriptLine) {
    state.modality.speech_lines.update(|lines| upsert_newest(lines, line, |line| &line.line_id));
}

/// Newest first. A line that arrived live after the request was sent stays.
fn merge_polled_lines(shown: &VecDeque<TranscriptLine>, polled: Vec<TranscriptLine>) -> VecDeque<TranscriptLine> {
    let mut merged = polled;
    for line in shown {
        if !merged.iter().any(|polled_line| polled_line.line_id == line.line_id) {
            merged.push(line.clone());
        }
    }
    merged.sort_by_key(|line| std::cmp::Reverse(line.timestamp_ns));
    merged.truncate(MAX_FEED_LEN);
    merged.into()
}

pub(super) async fn refresh_transcripts(state: &AppState) {
    let url = format!("/api/v1/transcripts?limit={MAX_FEED_LEN}");
    refresh_feed(state, PolledFeed::Transcripts, &url, read_records::<TranscriptResponse>, |transcripts| {
        let speech_lines = state.modality.speech_lines;
        let polled = transcripts.into_iter().map(TranscriptLine::from).collect();
        let merged = speech_lines.with_untracked(|shown| merge_polled_lines(shown, polled));
        // The panel rebuilds its rows, and with them the focus, on every change.
        if speech_lines.with_untracked(|shown| *shown != merged) {
            speech_lines.set(merged);
        }
    })
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(id: &str, timestamp_ns: i64) -> TranscriptLine {
        TranscriptLine {
            line_id: id.to_string(), device_id: String::new(), text: String::new(), confidence: 0.0, timestamp_ns,
        }
    }

    #[test]
    fn a_poll_adds_what_was_missed_and_keeps_a_newer_live_line() {
        let shown = VecDeque::from([line("live", 9), line("old", 1)]);
        let merged = merge_polled_lines(&shown, vec![line("missed", 5), line("old", 1)]);
        assert_eq!(merged, [line("live", 9), line("missed", 5), line("old", 1)]);
        assert_eq!(merge_polled_lines(&merged, vec![line("missed", 5), line("old", 1)]), merged);
    }
}
