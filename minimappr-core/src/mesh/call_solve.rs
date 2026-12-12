//! A call's solve as a self-contained job. The host plans it with its state
//! at hand (clips placed on the island clock and map), a solver runs it with
//! no host state (the phone: a worker thread outside the device lock; the
//! simulator and tests: inline), and the host applies the outcome only if
//! the clocks and layout it was planned against still hold
//! (`call_pipeline_solve`).

use crate::onset_clustering::attribution_cascade::LocoRerunBudget;
use crate::protocol::wire_codes::FrequencyBandHz;

use super::call_attribution::attribute_window_clusters;
use super::call_pipeline_types::{CallLocalizationRequest, ClipSetLocalizer, LocalizedCluster};
use super::config::MeshAttributionConfig;
use super::couple_bearing::{CoupleBearingConfig, PairTdoaMeasurement};

#[derive(Debug, Clone, PartialEq)]
pub enum CallSolveKind {
    /// Two clips: the pair TDOA only (the cone needs the host's baseline).
    CoupleTdoa { call_band: FrequencyBandHz, config: CoupleBearingConfig },
    /// Enough clips for a fix: every source cluster, attributed.
    SourceClusters { attribution: MeshAttributionConfig },
}

#[derive(Debug, Clone, PartialEq)]
pub struct CallSolveJob {
    pub request: CallLocalizationRequest,
    pub kind: CallSolveKind,
}

impl CallSolveJob {
    pub fn call_id(&self) -> u64 {
        self.request.call_id
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum CallSolveResult {
    CoupleTdoa(Result<PairTdoaMeasurement, String>),
    SourceClusters(Result<Vec<LocalizedCluster>, String>),
}

/// The job travels back with its result: the host re-checks the clips'
/// clock epochs against the request it planned.
#[derive(Debug, Clone, PartialEq)]
pub struct CallSolveOutcome {
    pub job: CallSolveJob,
    pub result: CallSolveResult,
}

impl CallSolveOutcome {
    /// The solver could not run the job (worker stopped, localizer panicked):
    /// the call completes as a visible failure, never silently.
    pub fn failed(job: CallSolveJob, reason: String) -> Self {
        let result = match job.kind {
            CallSolveKind::CoupleTdoa { .. } => CallSolveResult::CoupleTdoa(Err(reason)),
            CallSolveKind::SourceClusters { .. } => CallSolveResult::SourceClusters(Err(reason)),
        };
        Self { job, result }
    }
}

/// Run one job. Pure in the host's state: only the localizer is touched.
pub fn solve_call(job: &CallSolveJob, localizer: &dyn ClipSetLocalizer) -> CallSolveResult {
    match &job.kind {
        CallSolveKind::CoupleTdoa { call_band, config } => CallSolveResult::CoupleTdoa(localizer.measure_couple_tdoa(&job.request, *call_band, config)),
        CallSolveKind::SourceClusters { attribution } => {
            let clusters = localizer.localize_clusters(&job.request).map(|mut clusters| {
                // LOCO reruns are budgeted per window, keyed by call id; a
                // call's clusters are all attributed here, so a budget per
                // job is the whole budget that call ever sees.
                let mut loco_budget = LocoRerunBudget::default();
                attribute_window_clusters(&job.request, &mut clusters, localizer, attribution, &mut loco_budget);
                clusters
            });
            CallSolveResult::SourceClusters(clusters)
        }
    }
}

pub fn run_call_solve(job: CallSolveJob, localizer: &dyn ClipSetLocalizer) -> CallSolveOutcome {
    let result = solve_call(&job, localizer);
    CallSolveOutcome { job, result }
}

/// How the host runs the solves its call pipeline plans.
#[derive(Clone, Copy)]
pub enum CallSolveExecution<'localizer> {
    /// Solve within the step, as the simulator and unit tests do.
    Inline(&'localizer dyn ClipSetLocalizer),
    /// Hand each job out as `HostAction::SolveCall`; the outcome returns
    /// as `HostInput::CallSolved`.
    Deferred,
}
