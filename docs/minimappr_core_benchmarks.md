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

### Apple M2 Mac (dev laptop), rustc 1.94, 2026-12-14, commit before Phase 1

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

### Combined, quiet machine (Apple M2, 2026-12-14, after 1.1, 1.2, 1.4, 1.5, 1.6 and the sidelobe top-k fix)

Measured with `-- --baseline before` against the table above, nothing else
running. The per-item sections below were measured while several agents
benched in parallel, so treat their absolute numbers as noisy; this table is
the reference.

| Bench | Before | After | Change |
|---|---|---|---|
| `srp_tetra_solve_16k_80ms_interp4` | 575 µs | 306 µs | −47% |
| `srp_5_tetra_km_solve` | 1.015 s | 567 ms | −44% |
| `gcc_phat_16384_lag8` | 863 µs | 720 µs | −14% |
| `gcc_phat_4096_lag8` | 195 µs | 130 µs | −33% |
| `localize_onset_clusters_3_tetra_0p9s` | 148 ms | 57 ms | −62% |
| `localize_onset_clusters_3_tetra_0p9s_cached` | — | 55 ms | (new) |
| `solve_cartesian_tdoa_5_node` | 76 µs | 78 µs | unchanged (not in Phase 1) |

Probes: the km position is bit-identical to the baseline; the tetra direction
moves in the 7th significant digit (realfft roundoff, item 1.2).

**Sidelobe top-k (`gcc_phat_quality.rs`):** `peak_to_sidelobe_quality` fully
sorted every ring value to read the top 3; a profile put that at ~46% of the
km solve. It now selects the top 3 (`select_nth_unstable_by`) and sorts only
those, which keeps the summation order and so the bits.

**1.3 km target (< 100 ms) is not met.** What remains is dominated by ~190
inverse FFTs of 2^18 points (one per cross-node pair over the km lag span).
Reaching 100 ms needs fewer or shorter transforms (decimated cross-node pairs
or a narrower span from a coarse first pass): a behaviour change, so it goes
behind a flag with an E5/km e2e gate, not into this parity-preserving phase.
The Python polyphase 4x port (C1 2e60bc23) was not taken: it changes rounding
(Python matched to ~1e-16, not bit-exact) and does not remove the transforms.

### 1.4 Onset clustering caches (2026-12-14)

Changes: `OnsetClusteringGeometryCache` + `localize_onset_clusters_with_cache`
(FFT plans/scratch, Hann/Tukey windows, the window grid and its lag tables
kept per geometry, LRU-bounded; `localize_onset_clusters` is a wrapper); lag
tables built from per-sensor distance tables; `interp` (and so
`PairCorrelationCurve::value_at`) finds its knot by an evenly-spaced guess
plus an exact short walk instead of bisection; the template's density and
spectrum computed once per FFT length per frame; `median` by selection. The
sidecar parks up to two caches across compute-pool threads
(`dsp_compute_onset_clusters.rs`); `OnsetClipSetLocalizer` holds one.

Bench (Mac, heavily loaded by parallel agents, load average 22–30, so old and
new binaries were run interleaved, three rounds):

| Round | before | after | after, cached |
|---|---|---|---|
| 1 | 575 ms | 189 ms | 152 ms |
| 2 | 249 ms | 87 ms | 96 ms |
| 3 | 336 ms | 195 ms | 114 ms |

About 1.7–3x per round. The geometry cache adds little on this bench
(cached vs uncached is within noise): most of the gain is the lag tables,
`value_at` and the median, which every call gets. Re-measure on a quiet
machine and on the Bluefin box.

Parity: output is bit-identical. Six windows (three-node and single-tetra
direction grids, four-node, two-source, phone config with cell pooling and
envelope correlation) dumped with `{:?}` before and after are byte-equal;
`geometry_cache_tests` checks cached == uncached across geometry changes and
evictions; Python cross-language parity tests pass.

Not done: real FFTs. Packing real input into a half-length rustfft would
change the last bits (different arithmetic order), so it cannot stay
bit-identical. Follow-up once `realfft` lands, with the parity tests'
tolerance as the gate.

### 1.2 GCC-PHAT workspace (realfft r2c/c2r + lag-only evaluation), 2026-12-14

`GccPhatWorkspace` (`gcc_phat_workspace.rs`, thread-local behind the
unchanged `gcc_phat` / `gcc_phat_banded` / `tetrahedral_gcc_phat` wrappers and
the SRP pair sweep) caches realfft plans, pad/scratch/cross-spectrum buffers
and per-geometry twiddle tables. Spectra are rfft half spectra. Only lags
`-ring..=ring` (the search window plus the sidelobe-quality ring) are
evaluated: a compact pair sums its in-band bins directly
(`gcc_phat_lag_dft.rs`, exact twiddles from an f64 table, so float roundoff is
the only difference); a wide (km) pair or an oversized table takes the full c2r
IFFT, as the cost model in `use_lag_dft` decides. `tetrahedral_gcc_phat` now
shares each channel's spectrum across its three pairs.

The Mac was heavily loaded by parallel agents, so old (aed468ac) and new
were run back-to-back twice; ranges are the two medians:

| Bench | Before | After |
|---|---|---|
| `srp_tetra_solve_16k_80ms_interp4` | 1.63–2.53 ms | 0.33–0.46 ms |
| `gcc_phat_4096_lag8` | 490–813 µs | 172–276 µs |
| `gcc_phat_16384_lag8` (IFFT path, table over cap) | 1.36–2.29 ms | 1.02–2.02 ms |
| `capture_plane/gcc_phat/single_pair/512` | 26–77 µs | 16–31 µs |
| `capture_plane/tetrahedral/6_pairs_512_samples` | 247–324 µs | 66–197 µs |

Parity: `gcc_phat_workspace_tests.rs` keeps the old complex-FFT
implementation as a reference and checks every path (direct DFT and c2r,
PHAT-beta, bands, positive-lobe, interp 1/4, lengths 3–4096, km lag windows)
to 2e-5 of the peak (magnitudes), 1e-3 samples (delay) and 1e-4 (quality).
`gcc_phat_quality_parity_cases.json` and the bit-identity test for shared
SRP spectra pass unchanged; `cargo test -p minimappr-core`,
`-p minimappr-ingest-sidecar` and `pytest -k "gcc or parity or oracle"`
(211 passed) are green. The tetra probe's direction moves in the 7th digit.

### 1.5 Planner reuse + 1.6 sidecar render path (2026-12-14, Mac, noisy)

Other agents were benching on the same machine, so absolute numbers moved
2-4x between runs (untouched `gcc_phat` and `tetrahedral` benches swung ±30%).
Read the large ratios; treat anything under ~1.5x as noise. Core-only cases
were timed by a throwaway criterion crate against a `git archive` of aed468ac
("before") and this branch ("after"), median of the cleanest run each.

| Case | Before | After |
|---|---|---|
| `SensorStreamBuffer::window_ending_at` 30 s @ 48 kHz (wrapped 60 s ring) | 1.8-2.6 ms | 141 µs |
| `window_ending_at_with_gap_concealment` 30 s | 3.5-5.7 ms | 1.8 ms |
| `coverage_ending_at` 30 s | 3.2-6.2 ms | 1.7 ms |
| `window_centered_at` 80 ms | 3.7-4.1 µs | 344 ns |
| `append` 960 samples into a full 60 s buffer (prune every frame) | 1.8-2.3 µs | 192 ns |
| `capture_plane/buffer/append_32x512_samples` (criterion vs saved baseline) | | -55% |
| `capture_plane/buffer/coverage_query_after_32_frames` | | -64% |
| `MatchedFilter::correlate` 24 000 samples, 2048 template | 0.92-1.2 ms | 0.28-0.77 ms |
| `compute_pair_coherence_curves` 6 ch × 9600, 15 pairs (uncached wrapper) | 4.0-7.3 ms | 3.0-9.7 ms (noise; same work) |
| `WolaProcessor::new` + analyse 4 ch × 1 s, 512/128 | 3.2 ms | 3.1-3.8 ms (flat: one plan per extraction already) |
| `layout_srp` `localize/*` (searcher now keeps plans) | | -46%, -61%, +21% (noise-dominated) |
| Sidecar band-split render 4 ch × 3 s @ 48 kHz (old complex FFT vs real FFT + phasor, in-process, `birdnet_render_timing`) | 43.9 / 100 ms | 24.3 / 61 ms (1.6-1.8x) |
| Sidecar unsteered render: per-call planning removed (n = 144 000) | +12.6 ms per call | 0 |

Parity: 1.5 is bit-identical (same plans, same arithmetic; scratch reuse
only). The real-FFT render is checked against the old complex-FFT render kept
in `real_fft_render_equivalence_tests.rs`: max |diff| ≤ 1.5e-7 at peak ~0.3
over even/odd n up to 144 000, both high-band sources and a clamped band.
`dsp_compute` render windows and the ring-buffer reads are bit-identical.
Python `-k "birdnet or stream_buffer or parity"`: 331 passed, 11 skipped,
including `test_beamform_cross_language_parity.py` and
`test_classifier_high_band_reference_parity.py`.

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

Produced by `scripts/core_vs_python_scorecard.py` (helpers in
`tests/core_scorecard_*.py`; `--quick` smoke test in
`tests/test_core_vs_python_scorecard.py`). A Python mirror is retired only when
Rust is >= Python on all four axes, on both deploy boxes.

How each axis is measured (both languages get identical seeded inputs with ground truth):

- **Accuracy:** median / p90 error (position m, bearing deg, or horizontal m for
  onset clustering) over each side's covered cases, and again over the cases
  *both* sides covered; coverage = fraction of cases with a non-degraded result.
  Rust ties within 2 % + a small absolute floor count as "not worse".
- **Latency:** in-process wall time per call in each language (Python
  `perf_counter`; Rust oracles now report `compute_seconds`), median of 3
  repeats per case after a warm-up call, then p50 / p99 over cases. "Call" is
  the production call from Python: in-process for Python, the sidecar oracle
  subprocess round trip for Rust (the only Python-to-Rust path today; a pyo3
  binding would replace it in Phase 4, moving Rust's call toward its in-process
  number). The latency verdict uses the call column.
- **Reliability:** NaN results, errors (exceptions / oracle errors),
  non-convergence (no convergence flag exists on either side, so the proxy is a
  residual RMS above 10 raw sample periods), degraded results (refusals:
  Python `LocalizationError`, Rust `srp_phat_degraded_*`, no accepted onset cluster).
- **Envelope:** all 64 E5 range-matrix cells, at the estimator level. Each cell's
  geometry, clock errors and hand-measured positions are realized
  (`tests/range_matrix_cells.py`), one 80 ms window (SRP) or set of pair TDOAs
  with CRLB lag noise (Cartesian) is built, and each side's single result is
  judged by the E5 scorer (`score_cell`): pass = reaches the oracle's guaranteed
  class without claiming past its max honest class. Covariance containment is
  not gated, because neither oracle accepts the stated clock or position
  uncertainty. This is not the full-pipeline E5 run.

### Apple M2 (dev laptop), 2026-12-14, commit aed468ac + oracle timing fields, release sidecar, seed 20261214

| Pair | Side | Cases | Coverage | Error median / p90 (own covered cases) | Error median / p90 (both covered) | In-proc p50 / p99 (ms) | Call p50 / p99 (ms) | NaN | Errors | Non-conv | Degraded | E5 cells passed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cartesian_tdoa | python | 200 | 1 | 0.837 / 1.42 deg (n=40); 0.0412 / 9.06 m (n=160) | 0.837 / 1.42 deg (n=40); 0.0412 / 9.06 m (n=160) | 53.6 / 247 | 53.6 / 247 | 0 | 0 | 0 | 0 | 56/64 |
| cartesian_tdoa | rust | 200 | 1 | 0.837 / 1.42 deg (n=40); 0.0412 / 8.97 m (n=160) | 0.837 / 1.42 deg (n=40); 0.0412 / 8.97 m (n=160) | 0.163 / 2 | 14.7 / 19.7 | 0 | 0 | 0 | 0 | 56/64 |
| srp_phat_window | python | 60 | 1 | 0.901 / 2.31 deg (n=30); 0.451 / 2.97 m (n=30) | 0.901 / 2.31 deg (n=30); 0.451 / 2.97 m (n=30) | 56.6 / 241 | 56.6 / 241 | 0 | 0 | 1 | 0 | 49/64 |
| srp_phat_window | rust | 60 | 1 | 1.43 / 5.37 deg (n=30); 0.883 / 15.9 m (n=30) | 1.43 / 5.37 deg (n=30); 0.883 / 15.9 m (n=30) | 23.8 / 184 | 100 / 164 | 0 | 0 | 6 | 0 | 34/64 |
| onset_clustering | python | 45 | 1 | 1.83 / 14.8 m horiz (n=45) | 1.83 / 14.8 m horiz (n=45) | 1.57e+03 / 4.33e+03 | 1.57e+03 / 4.33e+03 | 0 | 0 | 3 | 0 | not measured |
| onset_clustering | rust | 45 | 1 | 1.83 / 14.8 m horiz (n=45) | 1.83 / 14.8 m horiz (n=45) | 430 / 1.61e+03 | 505 / 1.69e+03 | 0 | 0 | 3 | 0 | not measured |

Verdicts:

- **Cartesian solver** (`cartesian_tdoa.py` vs `tdoa_solver`): Rust >= Python on
  all four axes on this Mac (identical accuracy and E5 cells 56/64 as the parity
  gate implies; Rust call 15 ms via subprocess vs Python 54 ms in-process).
  Eligible for Phase 4.2 only after the Bluefin run confirms it.
- **SRP-PHAT window** (`SRPPhatLocalizer` vs `srp_phat`): **keep Python**. Rust
  is worse on accuracy (p90 5.4 deg vs 2.3 deg; 15.9 m vs 3.0 m), reliability
  (6 vs 1 non-converged), envelope (34 vs 49 E5 cells; it over-claims range on
  single-planar and planar + point cells and misses the 10 m four-node 3-D fix)
  and call latency.
- **Onset clustering** (`localize_onset_clusters`): **keep Python** for now.
  Accuracy and reliability are identical and Rust is faster (call p50 505 ms vs
  1.57 s), but the envelope is not measured (no onset-window E5 harness), so
  the bar is not met.

Caveats: this run shared the Mac with other agents' cargo builds and benches
(load average 40-140 on 8 cores), so absolute latencies are inflated and noisy.
Re-run latency on a quiet machine and on Bluefin before acting on it. The
accuracy, reliability and envelope numbers are deterministic for the seed.
The SRP pair compares two different algorithms with the same job (window in,
position out); Rust's call time includes JSON-encoding the raw samples.

Bluefin box: owed.
