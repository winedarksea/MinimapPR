//! Transcript lines of the COP feed: the history load and the upsert it shares
//! with live events.

use super::fetch_json;
use crate::state::{AppState, TranscriptLine, MAX_FEED_LEN};
use leptos::prelude::*;
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
struct TranscriptResponse {
    id: String,
    node_id: Option<String>,
    end_ns: i64,
    text: String,
    trigger_confidence: Option<f64>,
}

pub(crate) fn upsert_transcript_line(state: &AppState, line: TranscriptLine) {
    state.modality.speech_lines.update(|lines| {
        if let Some(index) = lines
            .iter()
            .position(|existing| existing.line_id == line.line_id)
        {
            lines.remove(index);
        }
        lines.push_front(line);
        while lines.len() > MAX_FEED_LEN {
            lines.pop_back();
        }
    });
}

pub(super) async fn fetch_transcript_history(state: &AppState) {
    let Some(transcripts) =
        fetch_json::<Vec<TranscriptResponse>>("/api/v1/transcripts?limit=50").await
    else {
        return;
    };
    // The server returns newest first. Insert oldest first so the shared
    // upsert helper preserves the same newest-first ordering as live events.
    for transcript in transcripts.into_iter().rev() {
        upsert_transcript_line(
            state,
            TranscriptLine {
                line_id: transcript.id,
                device_id: transcript.node_id.unwrap_or_default(),
                text: transcript.text,
                confidence: transcript.trigger_confidence.unwrap_or(0.0),
                timestamp_ns: transcript.end_ns,
            },
        );
    }
}
