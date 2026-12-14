//! Exact correlation values at a handful of lags by a direct real inverse
//! DFT over the in-band bins only.
//!
//! The lag search, the SRP steering samples and `peak_to_sidelobe_quality`
//! read only lags `-ring..=ring` around zero. For a compact pair (a 5 cm
//! tetra pair at interp 4 reads ~55 of 16384 lags) summing the in-band bins
//! at those lags costs less than the full c2r IFFT. The values are the same
//! sums the IFFT evaluates, not an approximation: twiddles come from a
//! per-geometry table computed in f64, so only the summation order (float
//! roundoff) differs from the FFT.

use num_complex::Complex32;

/// Twiddle tables kept per thread/workspace; the oldest is evicted past this.
const MAX_CACHED_TABLES: usize = 8;
/// Upper bound on one table's f32 entries (cos + sin), 4 MiB; with the
/// table count this bounds a thread's cache at 32 MiB.
pub(super) const MAX_TABLE_ENTRIES: usize = 1 << 20;
/// Independent accumulators so the dot products vectorize; fixed, so the
/// summation order (and hence every result) is deterministic.
const ACCUMULATOR_LANES: usize = 8;

/// `cos`/`sin(2 pi k t / transform_len)` for bins `first_bin..first_bin +
/// bin_count` and lags `t = 0..row_count`, row-major by lag.
struct LagDftTable {
    transform_len: usize,
    first_bin: usize,
    bin_count: usize,
    row_count: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl LagDftTable {
    fn build(transform_len: usize, first_bin: usize, bin_count: usize, row_count: usize) -> Self {
        let mut cos = Vec::with_capacity(row_count * bin_count);
        let mut sin = Vec::with_capacity(row_count * bin_count);
        let step = std::f64::consts::TAU / transform_len as f64;
        for lag in 0..row_count {
            for bin in first_bin..first_bin + bin_count {
                // Reduce k*t mod L in integers first so the angle stays exact.
                let angle = step * ((bin * lag) % transform_len) as f64;
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        Self {
            transform_len,
            first_bin,
            bin_count,
            row_count,
            cos,
            sin,
        }
    }
}

#[derive(Default)]
pub(super) struct LagDftTables {
    tables: Vec<LagDftTable>,
}

impl LagDftTables {
    fn table(
        &mut self,
        transform_len: usize,
        first_bin: usize,
        bin_count: usize,
        row_count: usize,
    ) -> &LagDftTable {
        let key_matches = |table: &LagDftTable| {
            table.transform_len == transform_len
                && table.first_bin == first_bin
                && table.bin_count == bin_count
        };
        match self.tables.iter().position(key_matches) {
            Some(index) if self.tables[index].row_count >= row_count => {}
            Some(index) => {
                // A wider pair of the same geometry: grow the cached table.
                self.tables[index] =
                    LagDftTable::build(transform_len, first_bin, bin_count, row_count);
            }
            None => {
                if self.tables.len() >= MAX_CACHED_TABLES {
                    self.tables.remove(0);
                }
                self.tables.push(LagDftTable::build(
                    transform_len,
                    first_bin,
                    bin_count,
                    row_count,
                ));
            }
        }
        let index = self
            .tables
            .iter()
            .position(key_matches)
            .expect("table inserted above");
        &self.tables[index]
    }

    /// Writes `x[t] * scale` for `t = -ring..=ring` into `lag_values[t + ring]`,
    /// where `x` is the real inverse DFT of length `transform_len` whose
    /// half spectrum is zero outside `first_bin..first_bin + weighted_re.len()`.
    /// `weighted_re` / `weighted_im` already carry the real-IFFT bin weight
    /// (1 for DC and the transform's Nyquist bin, 2 otherwise):
    /// `x[t] = sum re cos(theta k t) - im sin(theta k t)`, and `x[-t]` flips
    /// the sine term, so each table row yields two lags.
    pub(super) fn evaluate(
        &mut self,
        transform_len: usize,
        first_bin: usize,
        weighted_re: &[f32],
        weighted_im: &[f32],
        ring: usize,
        scale: f32,
        lag_values: &mut [f32],
    ) {
        let bin_count = weighted_re.len();
        let table = self.table(transform_len, first_bin, bin_count, ring + 1);
        for lag in 0..=ring {
            let row = lag * bin_count..(lag + 1) * bin_count;
            let cosine_sum = lane_dot(weighted_re, &table.cos[row.clone()]);
            let sine_sum = lane_dot(weighted_im, &table.sin[row]);
            lag_values[ring + lag] = (cosine_sum - sine_sum) * scale;
            lag_values[ring - lag] = (cosine_sum + sine_sum) * scale;
        }
    }
}

fn lane_dot(left: &[f32], right: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; ACCUMULATOR_LANES];
    let left_chunks = left.chunks_exact(ACCUMULATOR_LANES);
    let right_chunks = right.chunks_exact(ACCUMULATOR_LANES);
    let (left_tail, right_tail) = (left_chunks.remainder(), right_chunks.remainder());
    for (left_chunk, right_chunk) in left_chunks.zip(right_chunks) {
        for lane in 0..ACCUMULATOR_LANES {
            lanes[lane] += left_chunk[lane] * right_chunk[lane];
        }
    }
    for (lane, (left_value, right_value)) in left_tail.iter().zip(right_tail).enumerate() {
        lanes[lane] += left_value * right_value;
    }
    lanes.iter().sum()
}

/// Weighted (re, im) coefficients of `half_spectrum` bins in
/// `first_bin..=last_bin`, for [`LagDftTables::evaluate`].
pub(super) fn weighted_coefficients(
    half_spectrum_bin: impl Fn(usize) -> Complex32,
    first_bin: usize,
    last_bin: usize,
    transform_len: usize,
    weighted_re: &mut Vec<f32>,
    weighted_im: &mut Vec<f32>,
) {
    weighted_re.clear();
    weighted_im.clear();
    for bin in first_bin..=last_bin {
        let weight = if bin == 0 || 2 * bin == transform_len {
            1.0
        } else {
            2.0
        };
        let value = half_spectrum_bin(bin);
        weighted_re.push(weight * value.re);
        weighted_im.push(weight * value.im);
    }
}
