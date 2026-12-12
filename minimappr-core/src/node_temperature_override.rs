//! Per-node air temperature override (`NodeOverrides.temperature_c`) for a solve.
//! Python mirror: `minimappr/core/node_temperature_override.py`; both run
//! `tests/fixtures/node_temperature_override_cases.json`.
//!
//! Rule (one speed of sound per solve): when every solve sensor belongs to a
//! node with an override, the solve uses the mean of those nodes' overrides;
//! otherwise (any sensor's node has none, or is unknown) the environment's
//! temperature stands. A mixed solve's cross-node paths run through the outdoor
//! air the environment describes, so one indoor room must not set c for them.

use std::collections::{BTreeMap, BTreeSet};

/// Operator-enterable range (°C); outside it is a typo (e.g. Fahrenheit).
/// Same bounds as Python `models.NODE_OVERRIDE_TEMPERATURE_MIN_C` / `_MAX_C`.
pub const NODE_OVERRIDE_TEMPERATURE_MIN_C: f64 = -40.0;
pub const NODE_OVERRIDE_TEMPERATURE_MAX_C: f64 = 60.0;

/// Whether `temperature_c` is a usable override (finite and in range).
pub fn is_valid_node_temperature_override_c(temperature_c: f64) -> bool {
    temperature_c.is_finite()
        && (NODE_OVERRIDE_TEMPERATURE_MIN_C..=NODE_OVERRIDE_TEMPERATURE_MAX_C).contains(&temperature_c)
}

/// The override temperature for a solve whose sensors belong to
/// `sensor_node_ids` (one entry per sensor; `None` = node unknown), or `None`
/// to keep the environment's reading. The mean is a left fold in node-id
/// order, matching the Python mirror to the last bit.
pub fn solve_temperature_override_c<'a>(
    sensor_node_ids: impl IntoIterator<Item = Option<&'a str>>,
    node_temperature_overrides_c: &BTreeMap<String, f64>,
) -> Option<f64> {
    if node_temperature_overrides_c.is_empty() {
        return None;
    }
    let mut override_node_ids = BTreeSet::new();
    for node_id in sensor_node_ids {
        let node_id = node_id?;
        if !node_temperature_overrides_c.contains_key(node_id) {
            return None;
        }
        override_node_ids.insert(node_id);
    }
    if override_node_ids.is_empty() {
        return None;
    }
    let mut total_temperature_c = 0.0;
    for node_id in &override_node_ids {
        total_temperature_c += node_temperature_overrides_c[*node_id];
    }
    Some(total_temperature_c / override_node_ids.len() as f64)
}

#[cfg(test)]
#[path = "node_temperature_override_tests.rs"]
mod tests;
