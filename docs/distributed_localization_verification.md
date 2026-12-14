# Distributed (cross-node) localization — live verification runbook

Purpose: prove end-to-end that four separate single-microphone nodes combine into one
multi-node SRP-PHAT localization problem. This supersedes the 2026-05-30 4-node test, which
predates (a) the firmware per-node GPS position fix and (b) `cluster_aware_localization`
defaulting ON.

Background: automatic GPS geometry is implemented on both ingest paths. The thing this runbook
verifies is the *operational* chain that the unit tests stub out: real GPS →
distinct GPS-reported node positions → automatic cross-node TDOA with real clocks.

**Deployment rule (read first):** the Python server and Rust sidecar automatically build one
shared audio geometry per stream from node-reported GPS positions. No manually entered array
shape or cluster definition is required. Explicit cluster geometry remains supported when an
operator intentionally needs to limit the participating nodes.

---

## 0. Pre-flight (software — gates the live test)

Run these first; do not bring up hardware until they pass.

```bash
# Python: localization integration + ingest parity
.venv/bin/python -m pytest tests/test_cluster_aware_integration.py tests/test_ingest_parity.py -q

# Rust: automatic GPS geometry + shared-buffer tests
cd minimappr-ingest-sidecar
cargo test automatic_gps_geometry_uses_reported_positions_with_stable_sensor_indices
```

Expected: all green. These prove the combine logic; the live steps prove the plumbing around it.

---

## 1. Bring up the system

1. Start the server + (if using the Rust backend) the sidecar per `BETA_SETUP.md`.
   Build the sidecar with `scripts/build_rust.sh`.
2. Flash all four nodes with firmware that includes the per-node position fix (the working-tree
   change removing static `kNodePositionM = {6,0,2}` must be committed/built first).
3. Place the four nodes at **physically distinct** locations with real separation (meters), each
   with sky view for a GPS fix. Cross-node TDOA needs a real baseline between arrays.

---

## 2. Confirm distinct per-node positions  ← guards the original `[6,0,2]` defect

```bash
curl -s localhost:8000/api/v1/nodes | jq '.[] | {id, position_m, position_geo, time_quality}'
```

PASS when:
- every node's `position_m` is **different** (the 2026-05-30 failure was all nodes at `[6,0,2]`);
- `position_geo` reflects each node's real GPS location;
- the node's reported `gps.position_source` is `gps_nmea_uart`, **not** `fallback_static`
  (check node detail / registration payload if not surfaced in the list response).

FAIL → stop. If positions are identical or `fallback_static`, GPS is not feeding placement; fix
firmware/GPS before continuing (a degenerate baseline makes cross-node TDOA meaningless).

---

## 3. Confirm clock quality across nodes

From the same `/api/v1/nodes` output, check `time_quality` per node.

PASS when each node is `gps_locked` (or `gps_holdover` / `ntp_disciplined`).
WARN/FAIL on any `free_running` node — cross-node TDOA will be unreliable; let GPS lock or enable
NTP first. (The Rust sidecar refuses receipt-time fallback for TDOA, so a free-running node
contributes noise.)

---

## 4. Produce a sound and observe a cross-node localization

Make a sharp, repeatable sound at a known location inside the array footprint.

```bash
# DSP / localization counters (Rust backend)
curl -s localhost:8000/api/v1/dsp/status | jq '{total_localization_results}'

# Unified snapshot + recent detections/tracks
curl -s localhost:8000/api/v1/context/current | jq .
curl -s 'localhost:8000/api/v1/detections?limit=5' | jq '.[] | {id, label, position_m}'
curl -s 'localhost:8000/api/v1/tracks?limit=5' | jq .
```

PASS when:
- `total_localization_results` increments while sound is present;
- a result has `resolved_algorithm == "srp_phat"` (cross-node solve, not a single-point fallback);
- the pair count is consistent with 4 sensors (**6 pairwise TDOAs** = C(4,2));
- the estimated `position_m` lands plausibly near the true source — inside the array footprint,
  **not pinned to one node's location** (pinning indicates only one sensor contributed).

Cross-check both paths if running Rust ingest: localization manifests carry the automatic
`cluster_id` (`auto-gps`), and the Python fusion metric `total_localization_results` advances in
parallel.

---

## 5. Record results & close out

- Record PASS/FAIL per step (2–4) with the raw `position_m` values and a sample localization result.
- On full pass: update the `project-static-node-position-defect` memory to reflect that field
  positions are now distinct, and check the remaining boxes in `TODO.md` / Phase 2 of
  `plan-closeReleaseCriticalGaps.prompt.md`.
- On fail at step 2/3: the blocker is firmware/GPS/provisioning, not the localization pipeline —
  route it to the firmware position work, not the DSP path.

## Known limitation to note in the report

All nodes currently share a single fallback lat/lon (`node_config.h`). If GPS does not lock, every
node reports the **same** fallback position → degenerate baseline → cross-node TDOA fails. Distinct
surveyed fallback positions per node is a separate provisioning task (tracked in TODO.md).
