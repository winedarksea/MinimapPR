//! Per-reason detection funnel counters (use-case plan 5B): where a frame
//! stops on the sidecar path, trigger -> solve -> classification, so the live
//! (Rust) backend shows the same funnel as Python's `FusionMetrics`
//! `*_drops_by_reason` dicts.
//!
//! Reason strings are the shared vocabulary in
//! `tests/fixtures/detection_funnel_reason_vocabulary.json` (Python reuses the
//! same strings where the concept matches; see
//! `docs/localization_solve_contract.md`, "Detection funnel counters").
//!
//! Hot-path contract: each reason is a pre-registered enum indexing a fixed
//! array of `AtomicU64` (`Relaxed`), so recording never allocates, locks or
//! awaits. Only `snapshot` (the status endpoint) builds maps.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::diagnostics::IngestDiagnostics;
use minimappr_core::localization_sensor_entry::SolveAttemptKind;
use minimappr_core::srp_phat::{SrpPhatDegradation, SRP_PHAT_ALGORITHM};
use serde::Serialize;

/// Why a solve-eligible buffer's frame opened no event solve. Recorded once
/// per frame that no trigger (broadband or detector family) opened; the
/// reason is the broadband gate's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TriggerRejectionReason {
    /// Neither the absolute RMS gate nor the noise-floor-relative trigger cleared.
    BelowGate,
    /// Below the absolute gate while the reporter's relative floor was still
    /// warming up (it could not have fired yet).
    RelativeTriggerWarmUp,
    /// Within the geometry-aware same-event window of the last dispatched trigger.
    SameEvent,
    /// Loud enough, but the reporter's microphones did not hear the same sound
    /// (`dsp_same_sound_gate.rs`).
    DifferentSounds,
    /// Loud enough, but at most one of the reporter's three or more microphones
    /// is alive: a broken node, not rejected noise.
    FewerThanTwoLiveMicrophones,
    /// The level gate opened but the buffer's localization cadence was closed.
    CadenceClosed,
    /// Fewer solve-eligible sensors than SRP needs (point node): no trigger is evaluated.
    SinglePointNode,
}

impl TriggerRejectionReason {
    pub(crate) const ALL: [Self; 7] = [
        Self::BelowGate,
        Self::RelativeTriggerWarmUp,
        Self::SameEvent,
        Self::DifferentSounds,
        Self::FewerThanTwoLiveMicrophones,
        Self::CadenceClosed,
        Self::SinglePointNode,
    ];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::BelowGate => "below_gate",
            Self::RelativeTriggerWarmUp => "relative_trigger_warm_up",
            Self::SameEvent => "same_event",
            Self::DifferentSounds => "different_sounds",
            Self::FewerThanTwoLiveMicrophones => "fewer_than_two_live_microphones",
            Self::CadenceClosed => "cadence_closed",
            Self::SinglePointNode => "single_point_node",
        }
    }
}

/// Why an attempted sidecar solve (or a frame due one) produced no usable fix.
/// Named after the solver's own `resolved_algorithm` so a status reader and a
/// manifest reader see the same string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LocalizationDropReason {
    /// Every per-channel window was empty and no cadence wanted a result
    /// (Python `localization_drops_by_reason["no_window"]`).
    NoWindow,
    InsufficientChannels,
    SrpPhatDegradedPartialArray,
    /// The reference channel sat under the solver's energy floor.
    SrpPhatDegradedLowEnergy,
    SrpPhatDegradedNoReferencePairs,
    SrpPhatDegradedEmptyGrid,
    SrpPhatDegradedNoSrpPeak,
    /// An active channel id had no window or mic position (caller bug).
    SrpPhatDegradedInvalidChannelLayout,
    /// A `resolved_algorithm` this table does not know yet (e.g. a new
    /// `srp_phat_degraded_*`): counted visibly rather than lost; the
    /// vocabulary test pins the known set.
    UnmappedSolveOutcome,
    /// A real SRP fix under `min_localization_confidence` (the render's
    /// `fallback_reason` of the same name).
    LowLocalizationConfidence,
    /// Three point nodes whose height-constrained solve bounded neither a
    /// position nor a bearing (`height_constrained_tdoa_heard`).
    HeightConstrainedTdoaHeard,
}

/// A three-point-node fix (horizontal position or bearing) is as usable as an SRP one.
const RESOLVED_ALGORITHM_HEIGHT_CONSTRAINED: &str =
    minimappr_core::height_constrained::localization::HEIGHT_CONSTRAINED_ALGORITHM;

impl LocalizationDropReason {
    pub(crate) const ALL: [Self; 11] = [
        Self::NoWindow,
        Self::InsufficientChannels,
        Self::SrpPhatDegradedPartialArray,
        Self::SrpPhatDegradedLowEnergy,
        Self::SrpPhatDegradedNoReferencePairs,
        Self::SrpPhatDegradedEmptyGrid,
        Self::SrpPhatDegradedNoSrpPeak,
        Self::SrpPhatDegradedInvalidChannelLayout,
        Self::UnmappedSolveOutcome,
        Self::LowLocalizationConfidence,
        Self::HeightConstrainedTdoaHeard,
    ];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::NoWindow => "no_window",
            Self::InsufficientChannels => "insufficient_channels",
            Self::SrpPhatDegradedPartialArray => SrpPhatDegradation::PartialArray.as_str(),
            Self::SrpPhatDegradedLowEnergy => SrpPhatDegradation::LowEnergy.as_str(),
            Self::SrpPhatDegradedNoReferencePairs => SrpPhatDegradation::NoReferencePairs.as_str(),
            Self::SrpPhatDegradedEmptyGrid => SrpPhatDegradation::EmptyGrid.as_str(),
            Self::SrpPhatDegradedNoSrpPeak => SrpPhatDegradation::NoSrpPeak.as_str(),
            Self::SrpPhatDegradedInvalidChannelLayout => {
                SrpPhatDegradation::InvalidChannelLayout.as_str()
            }
            Self::UnmappedSolveOutcome => "unmapped_solve_outcome",
            Self::LowLocalizationConfidence => "low_localization_confidence",
            Self::HeightConstrainedTdoaHeard => {
                minimappr_core::height_constrained::localization::HEIGHT_CONSTRAINED_HEARD_ALGORITHM
            }
        }
    }

    /// The drop reason of an attempted solve's outcome; `None` for a usable
    /// fix. Mirrors `run_srp_math`'s render `fallback_reason` (without the
    /// omni override, which never accompanies an attempted solve).
    pub(crate) fn of_solve_outcome(
        resolved_algorithm: &str,
        confidence: f32,
        min_localization_confidence: f32,
    ) -> Option<Self> {
        if resolved_algorithm == SRP_PHAT_ALGORITHM
            || resolved_algorithm == RESOLVED_ALGORITHM_HEIGHT_CONSTRAINED
        {
            return (confidence < min_localization_confidence)
                .then_some(Self::LowLocalizationConfidence);
        }
        if let Ok(degradation) = resolved_algorithm.parse::<SrpPhatDegradation>() {
            return Some(degradation.into());
        }
        Some(
            Self::ALL
                .into_iter()
                .find(|reason| reason.as_str() == resolved_algorithm)
                .unwrap_or(Self::UnmappedSolveOutcome),
        )
    }
}

impl From<SrpPhatDegradation> for LocalizationDropReason {
    /// Exhaustive on purpose: a new core degradation reason fails to compile
    /// here until it has its own counter (and vocabulary fixture entry).
    fn from(degradation: SrpPhatDegradation) -> Self {
        match degradation {
            SrpPhatDegradation::InvalidChannelLayout => Self::SrpPhatDegradedInvalidChannelLayout,
            SrpPhatDegradation::PartialArray => Self::SrpPhatDegradedPartialArray,
            SrpPhatDegradation::LowEnergy => Self::SrpPhatDegradedLowEnergy,
            SrpPhatDegradation::NoReferencePairs => Self::SrpPhatDegradedNoReferencePairs,
            SrpPhatDegradation::EmptyGrid => Self::SrpPhatDegradedEmptyGrid,
            SrpPhatDegradation::NoSrpPeak => Self::SrpPhatDegradedNoSrpPeak,
        }
    }
}

/// Why a classifier render left without labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClassificationDropReason {
    /// The ClassificationWorker channel was full at hand-off.
    QueueFull,
    /// The priority queue shed its oldest backlog render.
    BacklogShed,
    /// The ClassificationWorker channel was closed (worker gone).
    ClassifierChannelClosed,
}

impl ClassificationDropReason {
    pub(crate) const ALL: [Self; 3] = [
        Self::QueueFull,
        Self::BacklogShed,
        Self::ClassifierChannelClosed,
    ];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::QueueFull => "queue_full",
            Self::BacklogShed => "backlog_shed",
            Self::ClassifierChannelClosed => "classifier_channel_closed",
        }
    }
}

/// Why a registered event / continuous classifier clip never reached the
/// classifier (each was only a `debug!` log before).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClassifierClipDropReason {
    /// More clips pending on a gate than the event-solve ledger holds.
    PendingOverLedgerCapacity,
    /// The clip's solve left the recent event-solve ledger before its audio arrived.
    SolveLeftLedger,
    /// A registry reorder moved the buffer channels under the solve's layout.
    ChannelsReordered,
    /// No channel covered the clip span.
    NoChannelCoverage,
    /// The clip's buffer (or its channel ids) was forgotten before the cut.
    BufferForgotten,
    /// An earlier clip of the gate was emitted within
    /// `classifier_event_clip_min_interval_seconds` of this onset.
    RateLimited,
    /// A different event whose onset is at or before an emitted or pending
    /// clip's (out-of-order solves); a repeat of the same event is not a drop.
    OnsetNotAdvancing,
}

impl ClassifierClipDropReason {
    pub(crate) const ALL: [Self; 7] = [
        Self::PendingOverLedgerCapacity,
        Self::SolveLeftLedger,
        Self::ChannelsReordered,
        Self::NoChannelCoverage,
        Self::BufferForgotten,
        Self::RateLimited,
        Self::OnsetNotAdvancing,
    ];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::PendingOverLedgerCapacity => "pending_over_ledger_capacity",
            Self::SolveLeftLedger => "solve_left_ledger",
            Self::ChannelsReordered => "channels_reordered",
            Self::NoChannelCoverage => "no_channel_coverage",
            Self::BufferForgotten => "buffer_forgotten",
            Self::RateLimited => "rate_limited",
            Self::OnsetNotAdvancing => "onset_not_advancing",
        }
    }
}

/// Attempt kinds a trigger can open (onset clusters and scheduled renders are
/// not triggers: they are counted by their own stages).
pub(crate) const TRIGGER_OPENED_KINDS: [SolveAttemptKind; 5] = [
    SolveAttemptKind::EventTriggerAbsoluteRms,
    SolveAttemptKind::EventTriggerNoiseFloorRelative,
    SolveAttemptKind::EventTriggerImpulse,
    SolveAttemptKind::EventTriggerSustainedNarrowband,
    SolveAttemptKind::ContinuousSourceCadence,
];

/// The manifest's `solve_provenance.attempt_kind` string for a trigger kind.
pub(crate) fn trigger_opened_kind_str(kind: SolveAttemptKind) -> &'static str {
    match kind {
        SolveAttemptKind::EventTriggerAbsoluteRms => "event_trigger_absolute_rms",
        SolveAttemptKind::EventTriggerNoiseFloorRelative => "event_trigger_noise_floor_relative",
        SolveAttemptKind::EventTriggerImpulse => "event_trigger_impulse",
        SolveAttemptKind::EventTriggerSustainedNarrowband => "event_trigger_sustained_narrowband",
        SolveAttemptKind::ContinuousSourceCadence => "continuous_source_cadence",
        SolveAttemptKind::ScheduledClassifierRender => "scheduled_classifier_render",
        SolveAttemptKind::NotAttempted => "not_attempted",
        SolveAttemptKind::OnsetCluster => "onset_cluster",
    }
}

fn trigger_opened_kind_index(kind: SolveAttemptKind) -> Option<usize> {
    TRIGGER_OPENED_KINDS
        .iter()
        .position(|candidate| *candidate == kind)
}

/// Lock-free funnel counters, owned by `IngestDiagnostics` (shared by the DSP
/// worker, compute payloads, the ClassificationWorker and the status route).
#[derive(Debug, Default)]
pub struct DspDetectionFunnelCounters {
    triggers_opened_by_kind: [AtomicU64; TRIGGER_OPENED_KINDS.len()],
    trigger_rejections_by_reason: [AtomicU64; TriggerRejectionReason::ALL.len()],
    localization_solves_attempted: AtomicU64,
    localization_solves_usable: AtomicU64,
    localization_drops_by_reason: [AtomicU64; LocalizationDropReason::ALL.len()],
    classification_drops_by_reason: [AtomicU64; ClassificationDropReason::ALL.len()],
    classifier_clip_drops_by_reason: [AtomicU64; ClassifierClipDropReason::ALL.len()],
    localization_cross_node_pairs_untrusted_clock_excluded: AtomicU64,
}

/// `/api/v1/dsp/status` `detection_funnel`. Reason maps omit zero counts,
/// like Python's `*_drops_by_reason` dicts (absent means 0).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct DspDetectionFunnelSnapshot {
    pub triggers_opened_by_kind: BTreeMap<String, u64>,
    pub trigger_rejections_by_reason: BTreeMap<String, u64>,
    pub localization_solves_attempted: u64,
    pub localization_solves_usable: u64,
    pub localization_drops_by_reason: BTreeMap<String, u64>,
    pub classification_drops_by_reason: BTreeMap<String, u64>,
    /// Event / continuous classifier clips registered but never rendered.
    pub classifier_clip_drops_by_reason: BTreeMap<String, u64>,
    /// Cross-node pairs refused for an untrusted clock (`CrossNodeClockUntrusted`);
    /// Python's FusionMetrics `localization_cross_node_pairs_untrusted_clock_excluded_count`.
    pub localization_cross_node_pairs_untrusted_clock_excluded: u64,
}

fn bump(counter: &AtomicU64) {
    counter.fetch_add(1, Ordering::Relaxed);
}

fn non_zero_counts<Reason: Copy>(
    reasons: &[Reason],
    counters: &[AtomicU64],
    name: impl Fn(Reason) -> &'static str,
) -> BTreeMap<String, u64> {
    reasons
        .iter()
        .zip(counters)
        .filter_map(|(reason, counter)| {
            let count = counter.load(Ordering::Relaxed);
            (count > 0).then(|| (name(*reason).to_string(), count))
        })
        .collect()
}

impl DspDetectionFunnelCounters {
    /// A trigger committed (its solve dispatched or parked for coverage).
    /// Non-trigger kinds are ignored: they have no trigger stage.
    pub(crate) fn record_trigger_opened(&self, kind: SolveAttemptKind) {
        if let Some(index) = trigger_opened_kind_index(kind) {
            bump(&self.triggers_opened_by_kind[index]);
        }
    }

    pub(crate) fn record_trigger_rejected(&self, reason: TriggerRejectionReason) {
        bump(&self.trigger_rejections_by_reason[reason as usize]);
    }

    /// One attempted SRP solve and its outcome (see `LocalizationDropReason::of_solve_outcome`).
    pub(crate) fn record_solve_outcome(
        &self,
        resolved_algorithm: &str,
        confidence: f32,
        min_localization_confidence: f32,
    ) {
        bump(&self.localization_solves_attempted);
        match LocalizationDropReason::of_solve_outcome(
            resolved_algorithm,
            confidence,
            min_localization_confidence,
        ) {
            Some(reason) => self.record_localization_drop(reason),
            None => bump(&self.localization_solves_usable),
        }
    }

    pub(crate) fn record_cross_node_pairs_untrusted_clock_excluded(&self, pair_count: usize) {
        self.localization_cross_node_pairs_untrusted_clock_excluded
            .fetch_add(pair_count as u64, Ordering::Relaxed);
    }

    pub(crate) fn record_localization_drop(&self, reason: LocalizationDropReason) {
        bump(&self.localization_drops_by_reason[reason as usize]);
    }

    pub(crate) fn record_classification_drop(&self, reason: ClassificationDropReason) {
        bump(&self.classification_drops_by_reason[reason as usize]);
    }

    pub(crate) fn record_classifier_clip_drop(&self, reason: ClassifierClipDropReason) {
        bump(&self.classifier_clip_drops_by_reason[reason as usize]);
    }

    pub fn snapshot(&self) -> DspDetectionFunnelSnapshot {
        DspDetectionFunnelSnapshot {
            triggers_opened_by_kind: non_zero_counts(
                &TRIGGER_OPENED_KINDS,
                &self.triggers_opened_by_kind,
                trigger_opened_kind_str,
            ),
            trigger_rejections_by_reason: non_zero_counts(
                &TriggerRejectionReason::ALL,
                &self.trigger_rejections_by_reason,
                TriggerRejectionReason::as_str,
            ),
            localization_solves_attempted: self
                .localization_solves_attempted
                .load(Ordering::Relaxed),
            localization_solves_usable: self.localization_solves_usable.load(Ordering::Relaxed),
            localization_drops_by_reason: non_zero_counts(
                &LocalizationDropReason::ALL,
                &self.localization_drops_by_reason,
                LocalizationDropReason::as_str,
            ),
            classification_drops_by_reason: non_zero_counts(
                &ClassificationDropReason::ALL,
                &self.classification_drops_by_reason,
                ClassificationDropReason::as_str,
            ),
            classifier_clip_drops_by_reason: non_zero_counts(
                &ClassifierClipDropReason::ALL,
                &self.classifier_clip_drops_by_reason,
                ClassifierClipDropReason::as_str,
            ),
            localization_cross_node_pairs_untrusted_clock_excluded: self
                .localization_cross_node_pairs_untrusted_clock_excluded
                .load(Ordering::Relaxed),
        }
    }
}

/// Records into the shared funnel when diagnostics are wired (always in the
/// binary; a bare test worker has none and records nothing).
pub(crate) fn record_detection_funnel(
    diagnostics: Option<&Arc<IngestDiagnostics>>,
    record: impl FnOnce(&DspDetectionFunnelCounters),
) {
    if let Some(diagnostics) = diagnostics {
        record(diagnostics.detection_funnel());
    }
}

#[cfg(test)]
#[path = "dsp_detection_funnel_counters_tests.rs"]
mod dsp_detection_funnel_counters_tests;
