//! Starts a parked event solve at the event's first arrival in the cluster,
//! whichever node's frame the worker read first.
//!
//! An event window starts at the onset its trigger frame located
//! (`localization_event_onset.rs`), and the first loud frame *processed* is the
//! trigger. That order is upload order and poll timing, not sound order: with
//! a far node read first, its onset-aligned window began after the sound had
//! passed the near nodes, so their windows held only noise and the solve
//! reported confident lags of nothing (2 km impulse on a 10 m cluster: 10.5 ms
//! residual, bearing 65 deg off). The other nodes' loud
//! frames were then refused as the same event.
//!
//! Those refused frames carry the missing evidence. While the solve waits for
//! coverage, each one whose onset is earlier than the window moves the window
//! back to it, if the sound could have travelled from that node to the trigger
//! node in between. The span already reaches the cross-node lag less half a
//! node-local window before the trigger's onset, so the window moves by at most
//! that half window plus the clock margin.

use super::*;

const NANOSECONDS_PER_SECOND_F64: f64 = 1_000_000_000.0;

/// When the event in `node_frame` began, on the buffer timeline; `None` for a
/// frame that did not stand above its node's floor.
pub(super) fn frame_onset_time_ns(node_frame: NodeFrameTrigger, frame_end_time_ns: i128) -> Option<i128> {
    let onset_offset_seconds = node_frame.onset_offset_seconds?;
    let onset_to_frame_end_seconds = node_frame.frame_seconds - onset_offset_seconds;
    Some(frame_end_time_ns - (onset_to_frame_end_seconds * NANOSECONDS_PER_SECOND_F64).round() as i128)
}

/// The onset a parked solve's window was started at; `None` for a trigger
/// that places its window otherwise (impulse, sustained call, cadence, or no
/// located onset), which stays where its family put it.
pub(super) fn onset_aligned_trigger_time_ns(
    trigger: Option<LocalizationTriggerSource>,
    event_frame: TriggerFrame,
) -> Option<i128> {
    matches!(
        trigger,
        Some(LocalizationTriggerSource::AbsoluteRms | LocalizationTriggerSource::NoiseFloorRelative)
    )
    .then(|| frame_onset_time_ns(event_frame.node_frame, event_frame.end_time_ns))
    .flatten()
}

impl DspWorker {
    /// Call for a frame that opened no event of its own.
    pub(super) fn start_parked_events_at_first_arrival(
        &mut self,
        owned: &OwnedManifestAudio,
        node_frame: NodeFrameTrigger,
        frame_end_time_ns: i128,
    ) {
        let Some(onset_time_ns) = frame_onset_time_ns(node_frame, frame_end_time_ns) else {
            return;
        };
        let layout = &owned.sensor_layout;
        let config = &self.config;
        let node_clock_quality = &self.node_clock_quality;
        self.deferred_localizations.start_no_later_than_onset(
            &owned.buffer_key,
            onset_time_ns,
            |trigger_node_id| {
                let travel_seconds = cross_node_travel_seconds(
                    layout,
                    config,
                    owned.effective_sound_speed_mps,
                    trigger_node_id,
                    &layout.reporting_node_id,
                    |node_id| {
                        node_clock_quality
                            .assessment(node_id)
                            .timing_uncertainty_seconds
                    },
                )?;
                // Onsets are located to one scan block.
                Some(((travel_seconds + ONSET_SCAN_BLOCK_SECONDS) * NANOSECONDS_PER_SECOND_F64).round() as i128)
            },
        );
    }
}

#[cfg(test)]
#[path = "dsp_event_first_arrival_tests.rs"]
mod dsp_event_first_arrival_tests;
