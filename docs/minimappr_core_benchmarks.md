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

## Python-vs-Rust scorecard verdicts

(Filled by `scripts/core_vs_python_scorecard.py`; one row per mirrored pair.)
