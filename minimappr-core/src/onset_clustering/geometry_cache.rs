//! Per-geometry state that onset clustering can keep across windows: FFT
//! plans and analysis windows (`SpectralTransforms`), the window's candidate
//! grid and its predicted-lag tables (`GridLagTables`).
//!
//! A window's grid and lags depend only on the sensor layout, node grouping,
//! sound speed, far-field range and config, which a sidecar or phone keeps
//! for many consecutive windows; rebuilding them each window was most of a
//! multi-node window's cost. Reuse is exact: a hit requires a bit-identical
//! key, so cached and fresh runs give identical output.

use std::collections::BTreeMap;

use super::config::OnsetClusteringConfig;
use super::numeric::SpectralTransforms;
use super::pipeline::OnsetClusteringInput;
use super::srp_grid::{CandidateGrid, GridLagTables};

/// Geometries kept by default (a host rarely alternates between more layouts).
pub const DEFAULT_CACHED_GEOMETRY_COUNT: usize = 2;
/// Default cap on per-pair lag values kept between windows, per geometry
/// (2^21 f64 = 16 MiB). A 3-tetra spatial grid is ~100k candidates, so this
/// keeps ~20 pair tables; per-sensor distance tables are kept regardless.
pub const DEFAULT_PAIR_TABLE_VALUE_BUDGET: usize = 1 << 21;

/// Everything a window's grid and lag tables are derived from, compared
/// bit-for-bit (floats by `to_bits`), so a hit can never change a result.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct WindowGeometryKey {
    sensor_position_bits: BTreeMap<String, [u64; 3]>,
    nodes: BTreeMap<String, Vec<String>>,
    sound_speed_bits: u64,
    far_field_default_range_bits: u64,
    /// The whole config, not just today's grid fields, so a grid setting
    /// added later cannot be missed by the key.
    config: OnsetClusteringConfig,
}

impl WindowGeometryKey {
    pub(super) fn of(
        input: &OnsetClusteringInput,
        nodes: &BTreeMap<String, Vec<String>>,
        config: &OnsetClusteringConfig,
    ) -> Self {
        Self {
            sensor_position_bits: input
                .sensor_positions_m
                .iter()
                .map(|(sensor, p)| (sensor.clone(), [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]))
                .collect(),
            nodes: nodes.clone(),
            sound_speed_bits: input.sound_speed_mps.to_bits(),
            far_field_default_range_bits: input.far_field_default_range_m.to_bits(),
            config: config.clone(),
        }
    }
}

struct CachedWindowGeometry {
    key: WindowGeometryKey,
    grid: CandidateGrid,
    lag_tables: GridLagTables,
}

/// Caller-owned cache for [`super::pipeline::localize_onset_clusters_with_cache`].
/// Bounded: at most `geometry_capacity` geometries (least recently used
/// evicted), each with at most `pair_table_value_budget` pair-lag values
/// carried between windows.
pub struct OnsetClusteringGeometryCache {
    transforms: SpectralTransforms,
    /// Least recently used first.
    geometries: Vec<CachedWindowGeometry>,
    geometry_capacity: usize,
    pair_table_value_budget: usize,
}

impl Default for OnsetClusteringGeometryCache {
    fn default() -> Self {
        Self::new(DEFAULT_CACHED_GEOMETRY_COUNT, DEFAULT_PAIR_TABLE_VALUE_BUDGET)
    }
}

impl OnsetClusteringGeometryCache {
    /// `geometry_capacity` is at least 1: the current window's geometry is
    /// always held until the next miss evicts it.
    pub fn new(geometry_capacity: usize, pair_table_value_budget: usize) -> Self {
        Self {
            transforms: SpectralTransforms::default(),
            geometries: Vec::new(),
            geometry_capacity: geometry_capacity.max(1),
            pair_table_value_budget,
        }
    }

    /// Geometries currently held.
    pub fn cached_geometry_count(&self) -> usize {
        self.geometries.len()
    }

    pub(super) fn transforms(&mut self) -> &mut SpectralTransforms {
        &mut self.transforms
    }

    /// Enforce the pair-table budget on every held geometry; called when a
    /// window finishes so the budget bounds memory retained between windows.
    pub(super) fn trim_retained_pair_tables(&mut self) {
        for cached in &mut self.geometries {
            cached.lag_tables.trim_pair_tables(self.pair_table_value_budget);
        }
    }

    /// The grid and lag tables for `key`, building the grid on a miss.
    pub(super) fn window_geometry(
        &mut self,
        key: WindowGeometryKey,
        build_grid: impl FnOnce() -> CandidateGrid,
    ) -> (&CandidateGrid, &mut GridLagTables) {
        match self.geometries.iter().position(|cached| cached.key == key) {
            Some(index) => {
                let mut hit = self.geometries.remove(index);
                hit.lag_tables.trim_pair_tables(self.pair_table_value_budget);
                self.geometries.push(hit);
            }
            None => {
                if self.geometries.len() >= self.geometry_capacity {
                    self.geometries.remove(0);
                }
                self.geometries.push(CachedWindowGeometry {
                    key,
                    grid: build_grid(),
                    lag_tables: GridLagTables::default(),
                });
            }
        }
        let newest = self.geometries.last_mut().expect("just pushed");
        (&newest.grid, &mut newest.lag_tables)
    }
}

#[cfg(test)]
#[path = "geometry_cache_tests.rs"]
mod tests;
