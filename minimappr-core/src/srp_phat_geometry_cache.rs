//! The near-field SRP grid and its mic-to-point distance table, cached per
//! sensor layout.
//!
//! Every solve over the same active channels at the same positions searches
//! the same grid (it depends only on those positions and the grid config),
//! so a caller that solves one layout repeatedly (the sidecar, per node
//! layout) builds it once. The distance table holds `|point - mic| + EPSILON`
//! per active mic and grid point: N·P square roots instead of the
//! 2·pairs·P the per-pair steering delay needs, with the same float ops, so
//! the scan is bit-identical to computing each delay from scratch.
//!
//! Sound speed and sample rate are not part of the key: the cached values
//! are distances; the delay division happens in the scan.

use super::{euclidean_distance, grid_from_bounds, HalfSpace, SrpPhatConfig, EPSILON};

/// Everything the grid and distance table depend on, compared bit-exactly.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SrpGridGeometryKey {
    /// Active channels in solve order (the grid's z half-space plane sums
    /// their heights in this order).
    channels: Vec<usize>,
    position_bits: Vec<[u32; 3]>,
    search_padding_bits: u32,
    search_height_above_mics_bits: u32,
    grid_resolution_bits: u32,
    max_grid_points: usize,
    half_space: HalfSpace,
}

impl SrpGridGeometryKey {
    fn new(active_channels: &[usize], mic_positions_m: &[[f32; 3]], config: &SrpPhatConfig) -> Self {
        Self {
            channels: active_channels.to_vec(),
            position_bits: active_channels
                .iter()
                .map(|&channel| mic_positions_m[channel].map(f32::to_bits))
                .collect(),
            search_padding_bits: config.search_padding_m.to_bits(),
            search_height_above_mics_bits: config.search_height_above_mics_m.to_bits(),
            grid_resolution_bits: config.grid_resolution_m.to_bits(),
            max_grid_points: config.max_grid_points,
            half_space: config.half_space,
        }
    }
}

/// One layout's grid and per-mic distances.
pub(super) struct SrpGridGeometry {
    key: SrpGridGeometryKey,
    pub(super) grid: Vec<[f32; 3]>,
    /// Row of each buffer channel in `distances_m`; `usize::MAX` when inactive.
    row_by_channel: Vec<usize>,
    /// Row-major `[row][point]`: `euclidean_distance(point, mic) + EPSILON`.
    distances_m: Vec<f32>,
}

impl SrpGridGeometry {
    fn build(key: SrpGridGeometryKey, mic_positions_m: &[[f32; 3]], config: &SrpPhatConfig) -> Self {
        let grid = grid_from_bounds(
            &key.channels,
            mic_positions_m,
            config.search_padding_m,
            config.search_height_above_mics_m,
            config.grid_resolution_m,
            config.max_grid_points,
            config.half_space,
        );
        let max_channel = key.channels.iter().copied().max().map_or(0, |channel| channel + 1);
        let mut row_by_channel = vec![usize::MAX; max_channel];
        let mut distances_m = Vec::with_capacity(key.channels.len() * grid.len());
        for (row, &channel) in key.channels.iter().enumerate() {
            row_by_channel[channel] = row;
            let mic_m = mic_positions_m[channel];
            distances_m.extend(grid.iter().map(|point_m| euclidean_distance(*point_m, mic_m) + EPSILON));
        }
        Self { key, grid, row_by_channel, distances_m }
    }

    /// Distance (+ EPSILON) from every grid point to active channel `channel`.
    pub(super) fn distances_m(&self, channel: usize) -> &[f32] {
        let row = self.row_by_channel[channel];
        let point_count = self.grid.len();
        &self.distances_m[row * point_count..(row + 1) * point_count]
    }
}

/// Bounded most-recently-used cache of SRP grid geometries, one per sensor
/// layout (active channels, their positions, grid config). Hold one per
/// thread that solves repeatedly; results are identical with or without it.
pub struct SrpPhatGeometryCache {
    /// Most recently used last.
    entries: Vec<SrpGridGeometry>,
    capacity: usize,
}

impl SrpPhatGeometryCache {
    /// A km-scale layout's entry is ~6 MB (60k points x 20 mics), so the
    /// default keeps a handful of layouts, not every one ever seen.
    pub const DEFAULT_CAPACITY: usize = 4;

    pub fn new() -> Self {
        Self::with_capacity(Self::DEFAULT_CAPACITY)
    }

    /// `capacity` layouts are kept (at least one).
    pub fn with_capacity(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self { entries: Vec::with_capacity(capacity), capacity }
    }

    /// Number of cached layouts.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// The geometry for this layout, built on a miss (evicting the least
    /// recently used entry when full).
    pub(super) fn geometry(
        &mut self,
        active_channels: &[usize],
        mic_positions_m: &[[f32; 3]],
        config: &SrpPhatConfig,
    ) -> &SrpGridGeometry {
        let key = SrpGridGeometryKey::new(active_channels, mic_positions_m, config);
        if let Some(index) = self.entries.iter().position(|entry| entry.key == key) {
            let entry = self.entries.remove(index);
            self.entries.push(entry);
        } else {
            if self.entries.len() >= self.capacity {
                self.entries.remove(0);
            }
            self.entries.push(SrpGridGeometry::build(key, mic_positions_m, config));
        }
        self.entries.last().expect("entry was just pushed")
    }
}

impl Default for SrpPhatGeometryCache {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for SrpPhatGeometryCache {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SrpPhatGeometryCache")
            .field("layouts", &self.entries.len())
            .field("capacity", &self.capacity)
            .finish()
    }
}

#[cfg(test)]
#[path = "srp_phat_geometry_cache_tests.rs"]
mod srp_phat_geometry_cache_tests;
