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

## Python-vs-Rust scorecard verdicts

(Filled by `scripts/core_vs_python_scorecard.py`; one row per mirrored pair.)
