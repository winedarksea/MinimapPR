//! Every tunable of the mesh state machines, grouped by concern. Defaults
//! follow the plan's numbers; the Layer 2 simulator overrides per scenario.

mod liveness;
mod event_log;
mod clip_fetch;
mod clip_readiness;
mod chirp_scheduler;
mod island_sync;
mod thermal;
mod classification_rota;
mod entity;
mod attribution;
mod faint_call_agreement;

pub use liveness::*;
pub use event_log::*;
pub use clip_fetch::*;
pub use clip_readiness::*;
pub use chirp_scheduler::*;
pub use island_sync::*;
pub use thermal::*;
pub use classification_rota::*;
pub use entity::*;
pub use attribution::*;
pub use faint_call_agreement::*;

use super::couple_bearing::CoupleBearingConfig;
pub use super::event_matcher::MatcherConfig;

pub const DEVICE_SAMPLE_RATE_HZ: f64 = 48_000.0;

/// Everything a node or host needs.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MeshConfig {
    pub liveness: LivenessConfig,
    pub event_log: EventLogConfig,
    pub matcher: MatcherConfig,
    pub clip_fetch: ClipFetchConfig,
    pub scheduler: ChirpSchedulerConfig,
    pub island_sync: IslandSyncConfig,
    pub thermal: ThermalConfig,
    pub rota: ClassificationRotaConfig,
    pub entity_contour: EntityContourConfig,
    pub fix_covariance_calibration: FixCovarianceCalibrationConfig,
    pub entity_tracking: EntityTrackingConfig,
    /// S5 species attribution for windows holding several source clusters.
    pub attribution: MeshAttributionConfig,
    /// Two-phone cone bearings for calls only a couple heard.
    pub couple_bearing: CoupleBearingConfig,
}
