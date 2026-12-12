//! Operator array overrides carried on a pushed placement: body-frame mic
//! offsets (`overrides.sensor_offsets_m`) and per-channel polarity
//! (`overrides.sensor_polarity`).
//!
//! Python pushes each only when it covers every channel the node reported
//! (`sidecar_site_geometry._with_array_overrides`, the rule its registry uses).
//! The sidecar applies one only when it also covers the packet's channel count:
//! a firmware that changed its channel count since the push keeps its own
//! offsets and unflipped audio until Python re-pushes, as on the Python path.

use minimappr_core::localization_sensor_entry::NodePlacement;

/// Channels a polarity override can address: the flip travels as a `u64`
/// bit mask, so ingest copies 8 bytes out of the geometry lock, not a Vec.
pub const MAX_POLARITY_OVERRIDE_CHANNELS: usize = u64::BITS as usize;

use super::{SiteGeometryFrame, SiteGeometryState};

impl SiteGeometryState {
    fn pushed_placement(&self, node_id: &str) -> Option<&NodePlacement> {
        match &self.frame {
            SiteGeometryFrame::Pushed { push, .. } => push.node_placements.get(node_id),
            SiteGeometryFrame::Automatic { .. } => None,
        }
    }

    /// The operator's body offsets for `node_id` when they cover `channel_count`.
    pub fn operator_sensor_offsets_m(
        &self,
        node_id: &str,
        channel_count: usize,
    ) -> Option<&[[f64; 3]]> {
        self.pushed_placement(node_id)?
            .sensor_offsets_m
            .as_deref()
            .filter(|offsets| offsets.len() == channel_count)
    }

    /// Per-channel signs for `node_id` when they cover `channel_count`.
    pub fn sensor_polarity_signs(&self, node_id: &str, channel_count: usize) -> Option<&[i8]> {
        self.pushed_placement(node_id)?
            .sensor_polarity
            .as_deref()
            .filter(|signs| signs.len() == channel_count)
    }

    /// Bit `c` set = ingest negates channel `c` of `node_id`; `0` when no
    /// override covers `channel_count` (validation caps it at 64 channels).
    pub fn operator_flipped_channel_mask(&self, node_id: &str, channel_count: usize) -> u64 {
        self.sensor_polarity_signs(node_id, channel_count)
            .map_or(0, flipped_channel_mask)
    }
}

pub fn flipped_channel_mask(signs: &[i8]) -> u64 {
    signs
        .iter()
        .enumerate()
        .filter(|(_, sign)| **sign < 0)
        .fold(0, |mask, (channel, _)| mask | (1u64 << channel))
}

/// Negates every channel whose bit is set in `flipped_channel_mask`
/// (bit-exact for the others).
pub fn apply_sensor_polarity(channels: &mut [Vec<f32>], flipped_channel_mask: u64) {
    for (channel_index, channel) in channels.iter_mut().enumerate().take(MAX_POLARITY_OVERRIDE_CHANNELS) {
        if flipped_channel_mask & (1u64 << channel_index) != 0 {
            for sample in channel.iter_mut() {
                *sample = -*sample;
            }
        }
    }
}

/// True when the placement carries an array override (an entry may hold
/// only these: the node keeps its GPS position and reported orientation).
pub(super) fn has_array_overrides(placement: &NodePlacement) -> bool {
    placement.sensor_offsets_m.is_some() || placement.sensor_polarity.is_some()
}

pub(super) fn validate_array_overrides(placement: &NodePlacement) -> Result<(), String> {
    if let Some(offsets_m) = &placement.sensor_offsets_m {
        if offsets_m.is_empty() {
            return Err("sensor_offsets_m must not be empty".to_string());
        }
        if !offsets_m.iter().flatten().all(|axis| axis.is_finite()) {
            return Err(format!("sensor_offsets_m must be finite (got {offsets_m:?})"));
        }
    }
    if let Some(signs) = &placement.sensor_polarity {
        if signs.is_empty() || signs.len() > MAX_POLARITY_OVERRIDE_CHANNELS {
            return Err(format!(
                "sensor_polarity must have 1..={MAX_POLARITY_OVERRIDE_CHANNELS} entries (got {})",
                signs.len()
            ));
        }
        if signs.iter().any(|sign| *sign != 1 && *sign != -1) {
            return Err(format!("sensor_polarity entries must be 1 or -1 (got {signs:?})"));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "dsp_geometry_config_array_overrides_tests.rs"]
mod dsp_geometry_config_array_overrides_tests;
