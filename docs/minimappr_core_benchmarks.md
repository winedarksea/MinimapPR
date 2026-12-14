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

## Python-vs-Rust scorecard verdicts

(Filled by `scripts/core_vs_python_scorecard.py`; one row per mirrored pair.)
