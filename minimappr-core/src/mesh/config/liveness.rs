//! Liveness, solo fallback and handover timers.

use crate::mesh::MeshMilliseconds;

/// Liveness, solo fallback and handover timers.
#[derive(Debug, Clone, PartialEq)]
pub struct LivenessConfig {
    pub node_heartbeat_interval_ms: MeshMilliseconds,
    pub host_announcement_interval_ms: MeshMilliseconds,
    /// Host silent this long on a live link: the successor considers it gone.
    pub host_silence_takeover_timeout_ms: MeshMilliseconds,
    /// Extra wait per succession rank, so rank 0 normally wins alone.
    pub takeover_stagger_per_rank_ms: MeshMilliseconds,
    /// Plan: a phone that loses the host for 15–30 s drops to solo.
    pub solo_fallback_timeout_ms: MeshMilliseconds,
    /// Host stops querying a node it has not heard from for this long.
    pub node_presence_timeout_ms: MeshMilliseconds,
}

impl Default for LivenessConfig {
    fn default() -> Self {
        Self {
            node_heartbeat_interval_ms: 5_000,
            host_announcement_interval_ms: 2_000,
            host_silence_takeover_timeout_ms: 6_000,
            takeover_stagger_per_rank_ms: 3_000,
            solo_fallback_timeout_ms: 20_000,
            node_presence_timeout_ms: 15_000,
        }
    }
}
