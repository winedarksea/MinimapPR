//! Predicted per-pair lags over a candidate grid (split from `srp_grid.rs`).
//! The tables are owned apart from [`LagCache`] so a host can keep them across
//! windows of one geometry (`geometry_cache`).

use std::collections::BTreeMap;

use super::cell_pooling::pair_lag_half_width_s;
use super::srp_grid::{distance, dot, subtract, CandidateGrid, Point3};

/// Predicted-lag tables for one grid and sensor layout. Owned separately from
/// [`LagCache`] so a caller can keep them across windows of the same geometry
/// (`pipeline::OnsetClusteringGeometryCache`); they are only valid for the
/// grid, positions and sound speed they were filled with.
#[derive(Debug, Default)]
pub struct GridLagTables {
    /// Spatial grids: distance from every candidate to each sensor, so a pair
    /// lag costs one subtraction per candidate instead of two square roots.
    sensor_distances: BTreeMap<String, Vec<f64>>,
    lags: BTreeMap<(String, String), Vec<f64>>,
    lag_half_widths: BTreeMap<(String, String), Vec<f64>>,
}

impl GridLagTables {
    /// Values held in the per-pair tables (the part that grows with pairs).
    pub fn pair_table_value_count(&self) -> usize {
        self.lags.values().chain(self.lag_half_widths.values()).map(Vec::len).sum()
    }

    /// Drop the per-pair tables when they hold more than `max_values`; the
    /// per-sensor distances (bounded by the sensor count) are kept.
    pub fn trim_pair_tables(&mut self, max_values: usize) {
        if self.pair_table_value_count() > max_values {
            self.lags.clear();
            self.lag_half_widths.clear();
        }
    }
}

enum LagTablesSlot<'tables> {
    Owned(GridLagTables),
    Borrowed(&'tables mut GridLagTables),
}

impl LagTablesSlot<'_> {
    fn get(&mut self) -> &mut GridLagTables {
        match self {
            Self::Owned(tables) => tables,
            Self::Borrowed(tables) => tables,
        }
    }
}

/// Predicted lags per sensor pair, shared by every frame of a window.
pub struct LagCache<'grid> {
    grid: &'grid CandidateGrid,
    positions: &'grid BTreeMap<String, Point3>,
    sound_speed_mps: f64,
    tables: LagTablesSlot<'grid>,
}

fn ensure_sensor_distances(
    tables: &mut BTreeMap<String, Vec<f64>>,
    grid: &CandidateGrid,
    sensor: &str,
    position: &Point3,
) {
    if !tables.contains_key(sensor) {
        let values = grid.points_m.iter().map(|point| distance(point, position)).collect();
        tables.insert(sensor.to_string(), values);
    }
}

impl<'grid> LagCache<'grid> {
    pub fn new(
        grid: &'grid CandidateGrid,
        positions: &'grid BTreeMap<String, Point3>,
        sound_speed_mps: f64,
    ) -> Self {
        Self {
            grid,
            positions,
            sound_speed_mps,
            tables: LagTablesSlot::Owned(GridLagTables::default()),
        }
    }

    /// A cache filling `tables`, which must come from this same grid,
    /// positions and sound speed (or be empty).
    pub fn with_tables(
        grid: &'grid CandidateGrid,
        positions: &'grid BTreeMap<String, Point3>,
        sound_speed_mps: f64,
        tables: &'grid mut GridLagTables,
    ) -> Self {
        Self {
            grid,
            positions,
            sound_speed_mps,
            tables: LagTablesSlot::Borrowed(tables),
        }
    }

    pub fn grid(&self) -> &'grid CandidateGrid {
        self.grid
    }

    /// Lag of `sensor_b` behind `sensor_a` at every candidate.
    pub fn lags(&mut self, sensor_a: &str, sensor_b: &str) -> &[f64] {
        let key = (sensor_a.to_string(), sensor_b.to_string());
        let grid = self.grid;
        let speed = self.sound_speed_mps;
        let tables = self.tables.get();
        if !tables.lags.contains_key(&key) {
            let position_a = self.positions[sensor_a];
            let position_b = self.positions[sensor_b];
            let values = if grid.is_direction_grid {
                let baseline = subtract(&position_b, &position_a);
                grid.directions
                    .iter()
                    .map(|direction| -dot(direction, &baseline) / speed)
                    .collect()
            } else {
                // Same expression as (|p - b| - |p - a|) / c, from cached distances.
                ensure_sensor_distances(&mut tables.sensor_distances, grid, sensor_a, &position_a);
                ensure_sensor_distances(&mut tables.sensor_distances, grid, sensor_b, &position_b);
                let distances_a = &tables.sensor_distances[sensor_a];
                tables.sensor_distances[sensor_b]
                    .iter()
                    .zip(distances_a)
                    .map(|(to_b, to_a)| (to_b - to_a) / speed)
                    .collect()
            };
            tables.lags.insert(key.clone(), values);
        }
        &tables.lags[&key]
    }

    /// Predicted lags plus the lag half-width each candidate's cell spans,
    /// for a grid that records cell half-steps.
    pub fn lags_and_cell_half_widths(&mut self, sensor_a: &str, sensor_b: &str) -> (&[f64], &[f64]) {
        let key = (sensor_a.to_string(), sensor_b.to_string());
        self.lags(sensor_a, sensor_b);
        let grid = self.grid;
        let speed = self.sound_speed_mps;
        let tables = self.tables.get();
        if !tables.lag_half_widths.contains_key(&key) {
            let half_steps = grid
                .cell_half_steps_m
                .as_ref()
                .expect("cell-pooled SRP needs a grid built with record_cell_half_steps");
            let position_a = self.positions[sensor_a];
            let position_b = self.positions[sensor_b];
            let values = grid
                .points_m
                .iter()
                .zip(half_steps)
                .map(|(point, steps)| {
                    pair_lag_half_width_s(point, steps, &position_a, &position_b, speed)
                })
                .collect();
            tables.lag_half_widths.insert(key.clone(), values);
        }
        (&tables.lags[&key], &tables.lag_half_widths[&key])
    }
}

