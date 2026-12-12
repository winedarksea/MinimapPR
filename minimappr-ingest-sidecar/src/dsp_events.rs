use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use tokio::sync::{broadcast, RwLock};

use crate::{dsp_worker::SharedDspState, manifests::DspManifest};

/// Default `--dsp-event-replay-max-bytes`. The replay ring also holds every
/// base64 `raw_audio_frame` upload, so a count bound alone (512) lets large
/// multichannel uploads pin far more memory than intended.
pub const DEFAULT_DSP_EVENT_REPLAY_MAX_BYTES: usize = 32 * 1024 * 1024;
/// Per-event allowance for the manifest's non-audio fields (ids, handles,
/// provenance JSON); the audio strings are counted exactly.
const REPLAY_EVENT_METADATA_BYTES_ESTIMATE: usize = 2 * 1024;

/// Approximate heap bytes one replayed manifest keeps alive.
fn replay_event_bytes(manifest: &DspManifest) -> usize {
    REPLAY_EVENT_METADATA_BYTES_ESTIMATE
        + manifest.raw_audio_bytes.as_ref().map_or(0, String::len)
        + manifest.raw_render_bytes.as_ref().map_or(0, String::len)
        + manifest.raw_payload.as_ref().map_or(0, Vec::len)
}

/// Recent events, bounded by both count and approximate bytes.
#[derive(Debug, Default)]
struct ReplayRing {
    events: VecDeque<(ReplayableDspEvent, usize)>,
    total_bytes: usize,
}

impl ReplayRing {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            events: VecDeque::with_capacity(capacity),
            total_bytes: 0,
        }
    }

    /// Appends, then evicts oldest past either bound; the newest event always
    /// stays (a lone oversized event is still replayable).
    fn push(&mut self, event: ReplayableDspEvent, max_events: usize, max_bytes: usize) {
        let event_bytes = replay_event_bytes(&event.manifest);
        self.events.push_back((event, event_bytes));
        self.total_bytes += event_bytes;
        while self.events.len() > 1
            && (self.events.len() > max_events || self.total_bytes > max_bytes)
        {
            if let Some((_, evicted_bytes)) = self.events.pop_front() {
                self.total_bytes -= evicted_bytes;
            }
        }
        if max_events == 0 {
            self.events.clear();
            self.total_bytes = 0;
        }
    }

    fn iter(&self) -> impl Iterator<Item = &ReplayableDspEvent> {
        self.events.iter().map(|(event, _)| event)
    }
}

#[derive(Clone, Debug)]
pub struct ReplayableDspEvent {
    pub event_id: u64,
    pub manifest: DspManifest,
}

#[derive(Clone, Debug, Default)]
pub struct ReplayWindow {
    pub events: Vec<ReplayableDspEvent>,
    pub gap_detected: bool,
    pub oldest_available_event_id: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct DspEventPublisher {
    tx: broadcast::Sender<ReplayableDspEvent>,
    recent_events: Arc<RwLock<ReplayRing>>,
    state: SharedDspState,
    next_event_id: Arc<AtomicU64>,
    replay_capacity: usize,
    replay_max_bytes: usize,
    recent_results_capacity: usize,
}

impl DspEventPublisher {
    pub fn new(
        state: SharedDspState,
        channel_capacity: usize,
        replay_capacity: usize,
        recent_results_capacity: usize,
    ) -> Self {
        let (tx, _rx) = broadcast::channel(channel_capacity);
        Self {
            tx,
            recent_events: Arc::new(RwLock::new(ReplayRing::with_capacity(replay_capacity))),
            state,
            next_event_id: Arc::new(AtomicU64::new(0)),
            replay_capacity,
            replay_max_bytes: DEFAULT_DSP_EVENT_REPLAY_MAX_BYTES,
            recent_results_capacity,
        }
    }

    /// Byte bound of the replay ring (`--dsp-event-replay-max-bytes`).
    pub fn with_replay_max_bytes(mut self, replay_max_bytes: usize) -> Self {
        self.replay_max_bytes = replay_max_bytes;
        self
    }

    pub fn subscribe(&self) -> broadcast::Receiver<ReplayableDspEvent> {
        self.tx.subscribe()
    }

    pub async fn publish(&self, manifest: DspManifest) -> ReplayableDspEvent {
        let event = ReplayableDspEvent {
            event_id: self.next_event_id.fetch_add(1, Ordering::Relaxed) + 1,
            manifest: manifest.clone(),
        };

        {
            self.recent_events.write().await.push(
                event.clone(),
                self.replay_capacity,
                self.replay_max_bytes,
            );
        }

        {
            let mut state = self.state.write().await;
            state.recent_results.push(manifest);
            while state.recent_results.len() > self.recent_results_capacity {
                state.recent_results.remove(0);
            }
        }

        let _ = self.tx.send(event.clone());
        event
    }

    pub async fn replay_after(&self, last_event_id: Option<u64>, limit: usize) -> ReplayWindow {
        let recent_events = self.recent_events.read().await;
        let oldest_available_event_id = recent_events.iter().next().map(|event| event.event_id);
        let Some(last_event_id) = last_event_id else {
            return ReplayWindow {
                oldest_available_event_id,
                ..ReplayWindow::default()
            };
        };

        let events = recent_events
            .iter()
            .filter(|event| event.event_id > last_event_id)
            .take(limit)
            .cloned()
            .collect::<Vec<_>>();

        ReplayWindow {
            events,
            gap_detected: oldest_available_event_id
                .is_some_and(|oldest| oldest > last_event_id.saturating_add(1)),
            oldest_available_event_id,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::dsp_worker::DspWorkerState;

    fn test_manifest(manifest_id: &str) -> DspManifest {
        DspManifest {
            manifest_id: manifest_id.to_string(),
            manifest_type: "classifier_render".to_string(),
            created_ns: 1,
            source_handles: vec![],
            derived_handle: None,
            localization: None,
            classifier_render: None,
            birdnet: None,
            coverage_stats: None,
            promotion_ready: false,
            env_samples: None,
            node_context: None,
            cluster_id: None,
            cluster_sensor_positions: None,
            raw_payload: None,
            raw_render_bytes: None,
            raw_audio_frame: None,
            raw_audio_bytes: None,
        }
    }

    #[tokio::test]
    async fn replay_after_detects_gap_when_cursor_falls_behind_ring() {
        let state = Arc::new(RwLock::new(DspWorkerState::default()));
        let publisher = DspEventPublisher::new(state, 8, 2, 50);

        publisher.publish(test_manifest("m1")).await;
        publisher.publish(test_manifest("m2")).await;
        publisher.publish(test_manifest("m3")).await;
        publisher.publish(test_manifest("m4")).await;

        let replay_window = publisher.replay_after(Some(1), 10).await;

        assert!(replay_window.gap_detected);
        assert_eq!(replay_window.oldest_available_event_id, Some(3));
        assert_eq!(replay_window.events.len(), 2);
        assert_eq!(replay_window.events[0].event_id, 3);
        assert_eq!(replay_window.events[1].event_id, 4);
    }

    fn manifest_with_audio_bytes(manifest_id: &str, audio_bytes: usize) -> DspManifest {
        DspManifest {
            raw_audio_bytes: Some("A".repeat(audio_bytes)),
            ..test_manifest(manifest_id)
        }
    }

    #[tokio::test]
    async fn replay_ring_evicts_oldest_past_the_byte_bound() {
        let state = Arc::new(RwLock::new(DspWorkerState::default()));
        let event_bytes = REPLAY_EVENT_METADATA_BYTES_ESTIMATE + 10_000;
        // Room for two such events by bytes, eight by count.
        let publisher = DspEventPublisher::new(state, 8, 8, 50)
            .with_replay_max_bytes(2 * event_bytes + event_bytes / 2);

        for manifest_id in ["m1", "m2", "m3", "m4"] {
            publisher
                .publish(manifest_with_audio_bytes(manifest_id, 10_000))
                .await;
        }

        let replay_window = publisher.replay_after(Some(0), 10).await;
        assert!(replay_window.gap_detected);
        assert_eq!(replay_window.oldest_available_event_id, Some(3));
        assert_eq!(replay_window.events.len(), 2);
        assert!(publisher.recent_events.read().await.total_bytes <= 2 * event_bytes);
    }

    #[tokio::test]
    async fn a_lone_oversized_event_stays_replayable() {
        let state = Arc::new(RwLock::new(DspWorkerState::default()));
        let publisher = DspEventPublisher::new(state, 8, 8, 50).with_replay_max_bytes(1);

        publisher.publish(manifest_with_audio_bytes("m1", 10_000)).await;
        publisher.publish(manifest_with_audio_bytes("m2", 10_000)).await;

        let replay_window = publisher.replay_after(Some(0), 10).await;
        assert_eq!(replay_window.events.len(), 1);
        assert_eq!(replay_window.events[0].manifest.manifest_id, "m2");
    }

    #[tokio::test]
    async fn replay_after_returns_only_events_newer_than_cursor() {
        let state = Arc::new(RwLock::new(DspWorkerState::default()));
        let publisher = DspEventPublisher::new(state, 8, 4, 50);

        publisher.publish(test_manifest("m1")).await;
        publisher.publish(test_manifest("m2")).await;
        publisher.publish(test_manifest("m3")).await;

        let replay_window = publisher.replay_after(Some(2), 10).await;

        assert!(!replay_window.gap_detected);
        assert_eq!(replay_window.oldest_available_event_id, Some(1));
        assert_eq!(replay_window.events.len(), 1);
        assert_eq!(replay_window.events[0].event_id, 3);
        assert_eq!(replay_window.events[0].manifest.manifest_id, "m3");
    }
}
