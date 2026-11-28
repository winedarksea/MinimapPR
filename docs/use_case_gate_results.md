# Use-case gate results

Scores of the three use-case benchmark gates on both ingest paths:

- **bird chorus** (`minimappr/sim/bird_chorus_gate.py`): individual recall, swaps,
  duplicates, species precision/recall, position error;
- **drone flyby** (`minimappr/sim/drone_flyby_gate.py`): time to first visible
  track on the live feed, update rate, continuity, ID switches, false tracks;
- **long-range ladder** (`minimappr/sim/long_range_ladder_gate.py`): detection
  rate, false alarms per hour, label, bearing/position error.

Each run replays a `minimappr-sim` bundle through the full app with the real
Rust sidecar (`rust_sidecar`) or Python direct ingest (`python_direct`), using
the real classifiers (`real`) or the constant stub (`stub`); see
`minimappr/sim/use_case_replay_bridge.py`. The full record (metrics, every
criterion, git sha, effective Settings) is the JSON under
`bench_results/use_case_gates/<gate>/<scenario>/` (git-ignored); the table below is
maintained by `minimappr/sim/use_case_gate_results.py::record_gate_result_row`,
one row per gate, scenario, backend, classifier and run label (a rerun with the
same key replaces its row). `+dirty` after the sha means tracked files had
uncommitted changes.

## Results

<!-- use-case-gate-results:start -->
| Gate | Scenario | Backend | Classifier | Run label | Result | Criteria (observed vs threshold) | Git | Recorded (UTC) | JSON |
|---|---|---|---|---|---|---|---|---|---|
<!-- use-case-gate-results:end -->

## Owner bench checklist

Hardware checks agents cannot run; record date, node, firmware build and outcome here.

- [ ] Wire mode 1 (pcm16 + shift + dither): tone at a known SPL and the quiet-room floor, before and after.
- [ ] Wire mode 2 (pcm24le): 10 min frame loss on Pico and S3 at field RSSI, plus a low-byte histogram.
- [ ] Fitted-rate timeline: two co-located nodes and one impulse over 30 min, with a heat ramp and a PPS unplug.
- [ ] GPS: 9600-baud board locks; a no-fix node is shown unplaced; clap at a known bearing with a heading override, tetra and planar.
