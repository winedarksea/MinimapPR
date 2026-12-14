# minimappr-core benchmarks and scorecard

Per-solve cost of the hot paths (`minimappr-core/benches/localization_hot_path.rs`)
and the Python-vs-Rust scorecard verdicts. Every performance change to core
records its before/after numbers here.

Run: `cargo bench -p minimappr-core --bench localization_hot_path`
(compare against a saved baseline with `-- --baseline before`).

## Bench cases

| Bench | What it times |
|---|---|
| `srp_tetra_solve_16k_80ms_interp4` | One Sirith tetra SRP-PHAT solve at the sidecar's live window (16 kHz, 80 ms, interp 4), default `SrpPhatConfig` |
| `srp_km/srp_5_tetra_km_solve` | Five tetra nodes over ~1 km, 4 s window at 8 kHz, every pair, default config |
| `gcc_phat_16384_lag8` / `gcc_phat_4096_lag8` | One `gcc_phat` pair, ±8 lag search |
| `onset_clustering/localize_onset_clusters_3_tetra_0p9s` | One 0.9 s onset-clustering window, three 5 cm tetras, 12 kHz |
| `solve_cartesian_tdoa_5_node` | The Cartesian TDOA solve on a 5-node ~20 m layout, noise-free |

Each bench prints a probe result before timing, so a bench never silently
times a degraded path (the km probe lands within 1 cm horizontally of the
truth; its z is unobservable from a flat network, see plan item 2.3).

## Baselines

### Apple M-series Mac (dev laptop), rustc 1.94, 2026-12-14, commit before Phase 1

| Bench | Median |
|---|---|
| `srp_tetra_solve_16k_80ms_interp4` | 575 µs |
| `srp_5_tetra_km_solve` | 1.015 s |
| `gcc_phat_16384_lag8` | 863 µs |
| `gcc_phat_4096_lag8` | 195 µs |
| `localize_onset_clusters_3_tetra_0p9s` | 148 ms |
| `solve_cartesian_tdoa_5_node` | 76 µs |

### Bluefin box (192.168.8.103)

Owed: run the same command on the box before and after Phase 1 lands.

## Phase 1 results

(Filled per item: before → after, parity evidence.)

### 1.1 Geometry-cached SRP solver + 1.3 km sampling (2026-12-14, branch `wt-srp-cache`)

What changed (`srp_phat_geometry_cache.rs`, `srp_phat_near_field.rs`):
- `SrpPhatGeometryCache` (bounded LRU, 4 layouts) holds the grid and an
  N·P mic-to-point distance table, keyed bit-exactly by the active channels,
  their positions and the grid config. The sidecar keeps one per
  compute-pool thread (`dsp_compute_srp_solve.rs`).
- The boundary escape reuses the first scan (scores, seeds, refinement)
  instead of rescanning the grid.
- Each pair's curve origin and step are read once per pair, not per point.
- Top-8 seeds and the score median come from `select_nth_unstable_by`
  (index tie-break, so the same seeds in the same order as the stable sort).

Parity: bit-identical. A scratch dump of 130 lines of `Debug` output
(localizations and pair TDOAs; tetra at 16/48 kHz with interp 1/4, pure
noise, all-zero windows, a planar array with each half-space, a 3-tetra
network with a pair filter, weights and a channel subset, and two km
solves; 23 of the cases take the boundary-escape path) was byte-identical
before and after. Python `-k "srp or parity or oracle"`: 222 passed.

Timing. The machine was shared with other benches, so criterion means
swung ±2x. These are best-of-N times from one process per build, run
interleaved:

| Bench | Before | After |
|---|---|---|
| tetra solve (16 kHz, 80 ms, interp 4), best of 2000 | 560–627 µs | 536–608 µs |
| 5-tetra km solve, best of 6 | 1.00–1.13 s | 0.95–1.08 s |

Why the gain is small: a `sample` profile of the km solve puts ~95% of the
time in the per-pair GCC-PHAT (`gcc_phat.rs`, plan item 1.2), not in the
SRP grid scan (~5%):
- ~46% is the full `sort_by` of ~236k ring values in
  `gcc_phat_quality::peak_to_sidelobe_quality`, which needs only the top 3.
  A `select_nth_unstable_by(2)` before the sort is bit-identical (all
  dumps byte-equal) and measured km 1.39 → 0.93 s in the same session. It
  was not committed here because it is outside this item's files.
- ~19% is the 262144-point inverse FFTs (190 pairs).
- The remainder is vec building, `hypot`/`powf` per bin, and the scan.

The < 100 ms km target is not reachable from the SRP side. The SRP scan
already samples each pair curve only at the grid's lags. The cost is in
making the curve: the peak search and the exact interpolated sidelobe
quality need the whole interpolated ring. Python's polyphase 4x upsampling
(C1 2e60bc23) is one 4x-shorter IFFT per phase, so it changes rounding
(Python 1e-16 in f64). It and the real-input FFTs belong to the
`gcc_phat.rs` workspace item (1.2). Even with the quality fix and r2c/c2r,
190 pairs of 2^18-point inverse transforms stay at roughly 0.2–0.4 s on
this Mac.

## Python-vs-Rust scorecard verdicts

(Filled by `scripts/core_vs_python_scorecard.py`; one row per mirrored pair.)
