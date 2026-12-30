# Localization solve contract (Rust sidecar <-> Python)

Source of truth for the wire shapes: `minimappr-core/src/localization_sensor_entry.rs`
(serde types) plus `PairTdoaDiagnostic` / `LocalizationManifestPayload` in
`minimappr-ingest-sidecar/src/manifests.rs`. The example JSON below is pinned
by the Rust test `contract_doc_example_round_trips_field_for_field`; when a field
changes, update the type, that test and this document together.

Status (milestone 2): the sidecar emits `solve_provenance` on every
`localization_result` and `classifier_render` (built in
`minimappr-ingest-sidecar/src/localization_solve_provenance.rs`), with
`excluded_pairs` from pair admission (R7,
`minimappr-ingest-sidecar/src/dsp_solve_pair_admission.rs`) and
`pair_tdoas[].is_cross_node` / `timing_uncertainty_seconds` on every admitted
pair, timed from `node_timing` (clock evidence, R5,
`minimappr-ingest-sidecar/src/dsp_node_clock_quality.rs`; section 7). A manifest without
`solve_provenance` is a legacy manifest.

Provenance v2 (use-case plan 0A, `schema_version` 2): adds the detector-family
`attempt_kind` values (3.1), `detector_family` (3.8) and `onset_cluster`
(section 9.1). It is backward compatible: Python accepts schema 1 and 2, and a
schema-1 manifest reads as `detector_family` `broadband` with no
`onset_cluster`. The classifier-render manifest gained
`classifier_render.{clip_kind, detector_family, clip_start_ns}` (section 13).

## 1. Where it appears

`localization.solve_provenance`, an object inside the `localization` payload of:

- `localization_result` manifests, and
- `classifier_render` manifests (the render carries a copy of the solve's
  `localization` payload, so the same `solve_id` appears on both).

A render does not localize its own trailing frame when its span contains the
latest event-triggered solve on its buffer: it solves that event's window
instead, so the stored detection is the event solve the render covers. When
the buffers still cover exactly the sensors the event solve used, the render
re-runs that solve and repeats its `solve_id`, `window_center_time_ns` and
layout snapshot (the `localization_result` published with the render repeats
it too; one `solve_id` is one solve, however many manifests carry it). When a
member whose audio arrived late now covers the window as well, the render
solves the fuller sensor set under a new `solve_id` (same window centre and
`attempt_kind`), and later covering renders repeat that one.

The key is omitted (not `null`) when the sidecar has no provenance to report.

## 2. `solve_provenance` fields

All fields are always present once the object is emitted. "nullable" means the
value can be JSON `null`.

| Field | JSON type | Meaning |
|---|---|---|
| `schema_version` | integer | `2` (`1` still accepted). Bumped on any incompatible change. |
| `solve_id` | string | Identifies one solve. A render covering the solve repeats the id. |
| `attempt_kind` | enum string | Why the solve ran (section 3.1). |
| `buffer_scope` | enum string | Which buffer the audio came from (3.2). |
| `cluster_id` | string, nullable | Cluster of the buffer; `null` for node-local solves. |
| `reporting_node_id` | string | Node whose packet produced the manifest. Not necessarily the only contributor; store separately from `cluster_id`. |
| `node_local_routing_reason` | enum string, nullable | Why the reporter solved node-local (section 3.7); `null` for cluster solves. |
| `coordinate_frame` | object | Frame of every `position_m` (section 4). |
| `layout_revision` | integer | Bumps whenever any sensor position in the layout changes, GPS updates included. |
| `geometry_push_revision` | integer, nullable | Revision of the geometry push in effect for this solve; `null` before any push. |
| `sensors` | array of sensor entries | Ordered solve sensors (section 5). Index `i` is buffer channel `i`. |
| `active_sensor_indices` | array of integers | Indices into `sensors` that took part in the solve. |
| `excluded_sensors` | array | `{sensor_index, sensor_id, reason}` for each sensor left out (section 6). |
| `excluded_pairs` | array | `{sensor_index_a, sensor_index_b, reason}` for each pair left out (section 6). |
| `node_timing` | array | Clock evidence per contributing node (section 7). |
| `window_center_time_ns` | integer | Packet-derived centre of the solve window, ns since the Unix epoch. This is the stored observation time; never substitute receipt time. |
| `window_seconds` | number | Solve window length, centred on `window_center_time_ns`: the node-local window (for an event on an array wider than about 60 cm, plus the time a sound needs to cross it), or for an event solve across nodes more than ~half a node-local window of lag apart, the cross-node event span (twice the max cross-node lag, derived from the layout's node geometry and bounded by the safety bound and buffer length; section 12). |
| `solve_sample_rate_hz` | integer | Rate of the solve buffer. |
| `detector_family` | enum string | Detector family whose trigger opened the solve (section 3.8). Schema 2; absent (schema 1) = `broadband`. |
| `onset_cluster` | object | Only on an `onset_cluster` solve: which cluster of which onset analysis window (section 9.1). Omitted otherwise (absent = none). |

### Index rule

Every index in the contract — `active_sensor_indices`, `excluded_sensors[].sensor_index`,
`excluded_pairs[].sensor_index_a/_b`, and `localization.pair_tdoas[].ch_a/ch_b` —
indexes **this solve's** `sensors` array. It is never a channel of the reporting
node and never an index into Python's registry. Map through `sensors[i].sensor_id`.

## 3. Enumerations

### 3.1 `attempt_kind`

| Value | Meaning |
|---|---|
| `event_trigger_absolute_rms` | Event trigger: the absolute RMS gate (wins when both gates fire). |
| `event_trigger_noise_floor_relative` | Event trigger: the node's frame stood `localization_trigger_noise_floor_relative_db` over its tracked noise floor while the absolute gate did not fire (milestone 2 / R4). |
| `scheduled_classifier_render` | Solved only because a classifier render was due on that frame. |
| `not_attempted` | No solve (omni fallback, heartbeat, too few channels). |
| `event_trigger_impulse` | Schema 2. Impulse family: the short-block excess sub-decision fired (plan 2A). |
| `event_trigger_sustained_narrowband` | Schema 2. Sustained narrowband family: a long-integration band trigger opened; the solve spans open to close (plan 2C). |
| `continuous_source_cadence` | Schema 2. A cadence solve while a trigger is open (plan 2D, section 9.2). Updates a track; starts one only as a provisional track with `live_track_provisional_tracks_visible_enabled`. |
| `onset_cluster` | Schema 2. One cluster of an onset-clustered analysis window; `onset_cluster` names it (plan 1A/1B). |

Only event-triggered solves may start a provisional track (P5):
`event_trigger_absolute_rms`, `event_trigger_noise_floor_relative`,
`event_trigger_impulse`, `event_trigger_sustained_narrowband` and
`onset_cluster` (Rust `SolveAttemptKind::is_event_triggered`, Python
`EVENT_TRIGGERED_ATTEMPT_KINDS`). On top of that a family policy with
`may_start_track: false` (the `continuous_source` default) denies starts, and
with `live_track_provisional_tracks_visible_enabled` a cadence solve may start
a provisional (hidden, unlabelled) track
(`minimappr/core/solve_track_start_policy.py`).

### 3.2 `buffer_scope`

| Value | Meaning |
|---|---|
| `node_local` | The reporting node's own channels only. |
| `explicit_cluster` | Operator-declared cluster (manifest `cluster_id` + `cluster_sensor_positions`). |
| `automatic_site_cluster` | The sidecar's automatic cluster of every positioned node on the stream (cluster id `auto-gps`). |

### 3.3 `coordinate_frame.kind`

| Value | `origin` / `projection` | Meaning |
|---|---|---|
| `site_enu` | set | East/north/up metres about the pushed `site_origin`; `frame_id` echoes the push. |
| `sidecar_automatic_enu` | both set once the first trusted GPS fix is seen (both `null` before); `projection` is `flat_wgs84_series` | ENU about an origin the sidecar chose (first trusted GPS fix) because nothing was pushed. `frame_id` is `null`, so Python must not accept these positions as site positions. |
| `explicit_cluster_positions` | both `null` | Positions copied verbatim from the manifest's explicit cluster geometry. |
| `node_body` | both `null` | The reporting node's own body-frame mic offsets (node-local solve). |

### 3.4 `projection`

| Value | Python equivalent |
|---|---|
| `flat_wgs84_series` | `LocalCoordinateFrame(mode="flat")` |
| `geodetic_ecef_enu` | `LocalCoordinateFrame(mode="geodetic")` |

### 3.5 `position_source` (sensor entries)

Precedence, highest first: pushed placement, then GPS, then the rest.

| Value | Meaning |
|---|---|
| `operator_override` | Pushed placement an operator entered (hand-measured / surveyed). Always admitted cross-node; its `position_std_m` widens the error. |
| `stationary_estimate` | Pushed placement from Python's filtered stationary-node estimate. |
| `reported_gps` | Raw packet GPS, used only for nodes with no pushed placement. |
| `fallback_static` | Firmware built-in position; untrusted for cross-node baselines. |
| `explicit_cluster_manifest` | From the manifest's `cluster_sensor_positions`. |
| `node_body_offset` | Body-frame offset of a node-local solve (no world position). |

### 3.6 `clock_source` and `node_timing[].time_quality`

`gps_locked`, `gps_holdover`, `ntp_disciplined`, `free_running`, `unknown`.
Firmware / Python `TimeQuality` spellings; legacy `ntp_sync` is read as
`ntp_disciplined` (as Python converts it on load); any other value is reported as `unknown`.

### 3.7 `node_local_routing_reason`

| Value | Meaning |
|---|---|
| `node_array_geometry_unusable` | 2-3 channels without usable offsets: the node cannot be placed in a cluster. |
| `node_position_untrusted_no_override` | No trusted world position (`fallback_static` or no fix) and no pushed placement. |
| `explicit_cluster_incomplete` | The manifest carries only one of `cluster_id` / `cluster_sensor_positions`. |
| `explicit_cluster_below_minimum_sensors` | The declared cluster has fewer sensors than an SRP solve needs. |
| `node_channels_missing_from_explicit_cluster` | Some of the node's channels are not in the declared sensor list. |

### 3.8 `detector_family`

| Value | Meaning |
|---|---|
| `broadband` | Today's trigger (absolute RMS gate or noise-floor-relative excess); also scheduled renders and non-solves. |
| `impulse` | Short transient (gunshot, clap). |
| `sustained_narrowband` | Long faint narrowband call (howl). |
| `continuous_source` | A source that keeps sounding (drone), solved every cadence. |

Each family has a policy (solve span, cooldown, cadence, classifier clip,
score pooling, whether it may start a track) from the Settings key
`localization_detector_family_policies` plus the per-family enable flags
(`minimappr-core/src/detector_families/policy.rs`, mirrored by
`minimappr/core/detector_family_config.py`, pinned by
`tests/fixtures/detector_family_policy_cases.json`). Every family but
`broadband` keeps its trigger cooldown and cadence under its own dispatch
gate key (the rate gate key plus `@detector_family=<family>`), so it never
consumes the broadband gate. All optional families are off by default.

## 4. `coordinate_frame`

```json
{"frame_id": "site-7", "kind": "site_enu",
 "origin": {"lat": 45.0, "lon": -93.0, "alt_m": 250.0},
 "projection": "flat_wgs84_series"}
```

| Field | JSON type | Meaning |
|---|---|---|
| `frame_id` | string, nullable | Echo of the pushed `site_frame_id`; `null` until Python has pushed. Python accepts a solve's positions only when this equals its own frame id; otherwise omni with a stated reason. |
| `kind` | enum string | Section 3.3. |
| `origin` | object, nullable | `{lat, lon, alt_m}` (Python `GeoPoint` names), degrees / metres. |
| `projection` | enum string, nullable | Section 3.4. |

Local axes: x = east, y = north, z = up, metres.

## 5. Sensor entry (`sensors[]`)

| Field | JSON type | Meaning |
|---|---|---|
| `sensor_id` | string | `<node_id>:ch<node_channel_index>`. |
| `node_id` | string | Owning node. |
| `node_channel_index` | integer | Channel on the owning node. |
| `position_m` | `[x, y, z]` numbers | **The snapshot this solve used**, in `coordinate_frame`. Re-solve with these, not with the current registry. |
| `sample_rate_hz` | integer | The sensor's own rate. |
| `position_source` | enum string | Section 3.5. |
| `position_std_m` | number, nullable | 1-sigma position accuracy of the sensor's node placement, per axis (read as isotropic); widens the published covariance (section 8). `null` when nothing states one, and then adds nothing. |
| `clock_source` | enum string | Section 3.6. |
| `clock_domain` | string | Timebase of the packet timestamps; currently always `utc`. |
| `clock_offset_std_s` | number, nullable | 1-sigma clock-offset uncertainty used for this sensor's pairs: its node's `node_timing[].clock_offset_std_s`. |

`clock_source` and `clock_offset_std_s` are filled from the solve's clock
snapshot (section 7); `unknown` / `null` only for a node with no snapshot entry.

Sensor world position = node position + R(body-to-world) x body offset, with
R the identity when the node has no orientation (rotation convention in section 9).

## 6. Exclusions

Every exclusion carries one `reason`:

| `reason` | Applies to | Meaning |
|---|---|---|
| `sample_rate_mismatch` | sensor, pair | Sensor rate differs from `solve_sample_rate_hz`. |
| `pair_baseline_below_minimum` | pair | Separation under `localization_min_pair_baseline_m`. |
| `coverage_below_threshold` | sensor, pair | Window coverage under the minimum ratio. |
| `timeline_residual_over_limit` | pair | A node's measured timeline residual exceeds `localization_cross_node_max_timeline_residual_seconds`; that node's cross-node pairs are dropped; its intra-node pairs stay admitted (they solve when it is the reporter, section 6.1). |
| `cross_node_clock_untrusted` | pair | A node has no common timebase with other nodes: its latest segment is off packet time (server or receipt time), or its clock is FREE_RUNNING or unreported (`unknown`; Python reads an absent class as FREE_RUNNING) and its timestamp differed from server time by more than `max_trusted_node_clock_skew_seconds` (`MAX_TRUSTED_NODE_CLOCK_SKEW_SECONDS`, 300 s, same constant in Python). Its cross-node pairs are dropped; its intra-node pairs stay admitted. Same rule on the Python path (`minimappr/core/cross_node_timing_trust.py`). |
| `node_position_untrusted_no_override` | sensor | `fallback_static` node with no pushed placement. |
| `node_array_geometry_unusable` | sensor | The node's own offsets fail validation for its channel count. |
| `max_solve_sensors_exceeded` | sensor | Beyond `localization_max_solve_sensors`. |

A weak clock class alone never excludes a pair; it raises that pair's
`timing_uncertainty_seconds`. The one clock exclusion is
`cross_node_clock_untrusted` (cross-node pairs only).

### 6.1 Pair admission

One admission is computed per solve from its layout snapshot, its active
sensors and the clock snapshot taken at trigger; a parked solve recomputes it
when it is released (coverage changed while it waited), and a render that
repeats an event solve repeats that solve's admission. Rules, applied to
every pair of sensors **not** already in `excluded_sensors` for
`sample_rate_mismatch`, `node_array_geometry_unusable` or
`max_solve_sensors_exceeded` (those sensors contribute no pair entries; the
sensor exclusion is the record), first match wins:

1. either sensor is not in `active_sensor_indices` -> `coverage_below_threshold`;
   1b. (once the solve's windows are cut; see below) the fraction of the
   window where *both* sensors hold received audio, after each gap is
   extended `localization_pair_coverage_gap_dilation_seconds` past its end,
   is under `localization_pair_min_covered_fraction` -> `coverage_below_threshold`;
2. sensor separation under `localization_min_pair_baseline_m` -> `pair_baseline_below_minimum` (same-node pairs included);
3. cross-node pair and either node's measured timeline residual is over
   `localization_cross_node_max_timeline_residual_seconds` -> `timeline_residual_over_limit`
   (that node's intra-node pairs stay admitted);
4. cross-node pair and either node is `cross_node_clock_untrusted` -> `cross_node_clock_untrusted`
   (that node's intra-node pairs stay admitted);
5. otherwise admitted.

**Rule 1b (joint coverage).** The whole-channel gate (`min_coverage_ratio`,
0.85, env `MINIMAPPR_DSP_MIN_COVERAGE_RATIO`) judges each channel alone, so
two channels can each pass it with disjoint gaps and still share too little
real audio. Rule 1b is the Python rule (`core/localization_pair_coverage.py`,
Rust `minimappr-core/src/localization_pair_coverage.rs`): the joint fraction
of the two windows' coverage masks (dilation rounds `seconds * rate` half to
even, as Python's `round`). It runs where a solve's windows meet its
admission (`SolvePairAdmission::exclude_low_joint_coverage_pairs`: the
dispatched solve, a released parked solve, a fuller covering-render re-solve)
on pairs rules 1-4 admitted, and appends its exclusions after theirs. A
solve whose windows have no gap is unchanged. At the defaults (0.85, no
dilation) a channel failing alone already fails rule 1, so 1b only adds
disjoint-gap pairs. Not yet applied to onset-cluster windows.

**Pair weights.** Every admitted pair carries an SRP weight: its joint
covered fraction when below 1, else exactly 1.0 (Python scales its
inverse-variance pair weight the same way). The weight multiplies the pair's
correlation in the SRP grid sum and its row in the reference-TDOA
Gauss-Newton fit, its residual RMS, the far-field ray residual and every
covariance term (`J^T W J`, the clock-offset and node-position sandwiches).
Weights multiply in last and weighted means divide by the summed weights, so
a gapless solve (all weights 1.0) is bit-identical to the unweighted solve.

When any solve window had a gap, the `localization` block also carries
`pairs_coverage_excluded` (pairs rule 1b dropped) and
`pairs_coverage_downweighted` (admitted solve pairs with weight < 1), the
names Python's `LocalizationResult` uses; both are omitted otherwise.

Pairs are listed with `sensor_index_a < sensor_index_b`. An excluded pair is
never correlated, so it is absent from `pair_tdoas` and contributes nothing to
the SRP grid, the reference TDOAs or the covariance. A node whose timeline is
over the limit, or whose clock is cross-node untrusted, is also left out of the beamformed classifier render (it
cannot be delay-aligned with other nodes); when that node is the reporter,
the render uses only its own channels.

SRP solves only the active sensors connected to the reporting node through
admitted pairs (its reference fit, centroid, aperture and grid assume one
connected array). So a timeline-rejected node that is not the reporter takes
no part in the solve: its intra-node pairs stay admitted (not listed in
`excluded_pairs`) but are not correlated and are absent from `pair_tdoas`,
and its sensors stay in `active_sensor_indices` (they were covered). When
the rejected node is the reporter, only its own channels solve. A reporter
with no covered sensor solves on the largest connected group.

```json
{"sensor_index": 3, "sensor_id": "point-c:ch0", "reason": "sample_rate_mismatch"}
{"sensor_index_a": 0, "sensor_index_b": 2, "reason": "timeline_residual_over_limit"}
```

## 7. `node_timing[]`

| Field | JSON type | Meaning |
|---|---|---|
| `node_id` | string | |
| `time_quality` | enum string | Section 3.6. |
| `clock_offset_std_s` | number, nullable | Node timing uncertainty (seconds): max of class default, reported holdover error, \|measured residual\|, active step penalty. |
| `timeline_residual_ns` | integer, nullable | Signed packet timestamp minus the node's buffer timeline, aggregated over the node's last `localization_timeline_residual_window_frames` frames (the frame residual at `localization_timeline_residual_percentile` of their magnitudes, sign kept; 50 = median); `null` until measured, or while the node is off packet time. |
| `last_timestamp_step_ns` | integer, nullable | Signed size of the most recent detected timestamp step (positive = clock jumped ahead); `null` if none. |
| `timestamp_step_count` | integer | Steps detected since the node was first heard (tracker entries are evicted after `localization_sensor_registry_stale_seconds` of silence). |
| `timeline_step_reanchor_count` | integer | Confirmed steps the node's buffer timeline was re-anchored on, same lifetime. Absent in older manifests (read as 0). |
| `timeline_drift_slew_count` | integer | Drift slews of the node's buffer timeline origin, same lifetime. Absent in older manifests (read as 0). |

One row per node in `sensors[]`, in sensor order, from the clock snapshot
taken when the solve was **triggered**; a parked / coverage-deferred solve
re-reads it when **released** (C3: a step re-anchor during the wait retimes
the parked audio, and a holdoff that cleared during the wait no longer
applies). Rules (Rust `dsp_node_clock_quality.rs`):

- **Per-frame evidence.** Decode keeps every frame's packet timestamp,
  `time_quality`, holdover predicted error (MMB3 section `0x0010`, only while
  `holdover_active`) and boot session, so a step between two frames of one
  upload is visible. `time_quality` is the latest frame's.
- **Class default.** `localization_clock_class_uncertainty_seconds[time_quality]`;
  `unknown`, or a class missing from the map, takes
  `localization_clock_unknown_uncertainty_seconds` (widened, never excluded).
  A node in the layout that has not streamed yet reports `unknown` with that default.
- **Off packet time.** A node whose latest segment carried no node timestamp
  (its audio sits on server or receipt time) reports `unknown` with
  `localization_clock_unknown_uncertainty_seconds`, a `null` residual and no
  gate, whatever class its frames claim, until a segment is on packet time again.
- **Step.** Between consecutive frames of one boot session (within or across
  uploads), packet-time advance minus sample-index advance / rate beyond
  `localization_timestamp_step_threshold_seconds`. It raises the node's
  uncertainty to `|step|` until the residual has stayed within the threshold
  for `localization_timestamp_step_recovery_holdoff_seconds` of the node's own
  sample time. The penalty is independent of the re-anchor below: a
  re-anchored node's cross-node pairs come back at once, but carry the step's
  widened uncertainty until the holdoff clears.
- **Boot-session change.** Not counted as a step (no step size exists: sample
  indices restart); clears the residual and holds
  `localization_clock_unknown_uncertainty_seconds` under the same recovery rule.
- **Residual.** Measured against the nominal-rate timeline the solve buffer
  placed the audio on (its current anchor extrapolated by sample count), only
  when the buffer runs on packet time. Both terms come from the node itself
  (its packet clock against its own sample clock), so the residual carries no
  acoustic delay and no other node. When the windowed residual exceeds
  `localization_cross_node_max_timeline_residual_seconds` the node's
  cross-node pairs are excluded (`timeline_residual_over_limit`); the flag
  clears only once the windowed residual is back under that limit times
  `localization_timeline_residual_over_limit_clear_ratio` (hysteresis), so a
  single jittery frame never flips it. With the timeline discipline on (the
  default) only an unconfirmed step or a clock flapping faster than the
  discipline can follow reaches the gate.
- **Timeline discipline (owner decision 2026-11-25).** Two corrections move
  the node's buffer timeline origin, on every channel of the node, on both
  ingest paths (Rust `minimappr-core/src/timeline_discipline.rs` driven by
  `dsp_node_clock_quality.rs`; Python `minimappr/core/timeline_discipline.py`
  driven by `SensorStreamBuffer.append`; decisions pinned by
  `tests/fixtures/timeline_discipline_parity_cases.json`). The mapping stays
  one straight line over the sample index, so no buffered audio is dropped or
  zero-filled; every buffered sample, pre-step ones included, is retimed onto
  the corrected clock (the sample clock never jumped, and a step is usually a
  re-sync correcting an offset the earlier packets already carried).
  - *Step re-anchor* (`localization_timeline_step_reanchor_enabled`): a
    flagged step is confirmed once `localization_timestamp_step_confirm_frames`
    frames (the flagged one included) agree with the stepped clock within the
    step threshold; the origin then shifts by their lower-median residual. A
    frame back on the pre-step timeline first cancels it (jitter), and a
    reboot cancels it too.
  - *Drift slew* (`localization_timeline_drift_slew_fraction`, 0 = off): when
    the windowed residual magnitude is above that fraction of the hard limit
    and not above the limit itself, the origin shifts by the windowed residual
    (recorded residuals shift with it), so steady crystal drift (20 ppm passes
    10 ms in about 8 minutes) never reaches the gate. Never while a step is
    pending; above the limit is not drift and is left to the gate.
  - A full buffer reset (correction beyond the buffer length, or an
    out-of-bounds frame) still clears the audio and counts in
    `reanchor_count` / `total_buffer_reanchors`; the discipline's origin
    shifts are counted apart (`timeline_step_reanchor_count`,
    `timeline_drift_slew_count` here and per Python sensor buffer;
    `total_timeline_step_reanchors`, `total_timeline_drift_slews` in
    `/api/v1/dsp/status`). Python mirrors the step penalty and the residual
    gate per buffer (C3, `core/node_clock_trust.py`), and receipt-time frames
    skip the discipline. The per-frame state machine (penalty held and
    reported, gate, windowed residual, sigma; overlapping steps keep the
    larger penalty, a buffer restart forgets the residual and keeps the
    penalty) is pinned on both paths by
    `tests/fixtures/clock_trust_parity_cases.json`. Off packet time
    (receipt-time audio) a held penalty is kept but not reported on either
    path: the node is timed as a free-running clock and is cross-node
    untrusted, and the penalty returns with packet time.
  - **Default behaviour change on the Python path (C3, not flag-gated;
    matches what the sidecar already did):** by default the Python path now
    drops a residual-gated node's cross-node pairs and widens sigma for the
    holdoff after every step. A node whose windowed residual is over
    `localization_cross_node_max_timeline_residual_seconds` has its
    cross-node pairs refused (counted as
    `cross_node_pairs_residual_gated_excluded`, apart from untrusted-clock
    refusals) until the residual is back under `limit * clear_ratio`; every
    detected timestamp step raises the node's sigma to the step size until
    the residual has stayed under the step threshold for
    `localization_timestamp_step_recovery_holdoff_seconds`. The quick ladder
    and the km e2e gate were unchanged by it.
  - *Clock pair weighting* (`localization_clock_pair_weighting_enabled`,
    default off, C3): the sidecar SRP weights each cross-node pair by
    `1 / (1 + (hypot(u_a, u_b) / sigma_ref)^2)` with `sigma_ref` one
    interpolated sample (`minimappr-core/src/clock_pair_weight.rs`, Python
    `inverse_variance_pair_weight` at quality 1; parity fixture
    `tests/fixtures/clock_pair_weight_parity_cases.json`), times its
    coverage weight. Same-node pairs weigh 1. Cross-node weights are divided
    by the best admitted cross-node pair's *nominal* weight (its nodes at
    their clock-class default sigma), so steady clocks of the network's best
    class weigh exactly 1 and the solve is bit-identical to the flag-off
    solve, for point nodes and arrays alike; only a sigma above the class
    default (step penalty, measured residual, holdover error) or a weaker
    class than the network's best down-weights a pair. (Normalising by the
    best pair's actual weight would erase the penalty whenever every
    cross-node pair shares the stepped node; the raw weights would leave two
    NTP tetras intra-array only, cross weight ~3e-5 against 1.) A node over
    the residual hard limit then keeps its cross-node pairs at that weight
    (on both paths), so it and its intra-array pairs stay in the solve; the
    render still leaves it out. Python's solvers keep absolute weights
    (P9's `inverse_variance_pair_weight`, rescaled uniformly only for the
    optimizer), so in a mixed array network they rank cross-node against
    intra-array pairs by the raw ratio; the two paths agree on point-only
    networks.
  - *Fitted rate* (`localization_timeline_rate_fit_enabled`, default on
    since use-case plan 4K): per node, packet time is regressed on sample
    index over 1 s buckets of the node's own sample clock (each bucket's
    lower-median frame) across the last 60 s, by exact integer least squares
    (Rust `minimappr-core/src/timeline_rate_fit.rs` +
    `sample_timeline_mapping.rs`, Python `core/timeline_rate_fit.py` +
    `core/sample_timeline_mapping.py`, pinned by
    `tests/fixtures/timeline_rate_fit_parity_cases.json`). Each closed bucket
    refits and replaces the whole line (origin at the newest bucket, slope =
    `rate_offset_ppb`), so crystal drift never builds a residual; at 0 ppb the
    mapping is today's arithmetic. A rate beyond +-200 ppm is a timeline
    break: it is reported and the fitter restarts, as it does on a confirmed
    step, a reboot or receipt-time audio. Order per frame: step re-anchor,
    residual, rate fit, drift slew (now a safety net). Counted as
    `total_timeline_rate_fits` in `/api/v1/dsp/status` (sidecar:
    `dsp_node_timeline_rate.rs`; Python: `BufferTimelineDiscipline`). Gate:
    under 20 ppm simulated drift the cross-node lag error RMS falls from
    3050 us to 25 us (`minimappr-sim-gates` `timeline_rate_fit_drift`).
  - *Measured residual in Python pair timing*
    (`localization_clock_measured_residual_uncertainty_enabled`, Python only,
    default off): Python direct ingest widens a node's timing uncertainty by
    its measured timeline residual, as the sidecar's assessment already does.

## 8. `localization.pair_tdoas[]` additions

`pair_tdoas` holds **admitted pairs only** (section 6.1). Existing fields are unchanged
(`ch_a`, `ch_b`, `delay_samples`, `lag_seconds`, `confidence`); `ch_a`/`ch_b`
index `solve_provenance.sensors`. `lag_seconds` is arrival at `ch_a` minus
arrival at `ch_b`. New fields (present on every pair the sidecar emits;
optional for legacy manifests):

| Field | JSON type | Meaning |
|---|---|---|
| `is_cross_node` | bool | The two sensors belong to different nodes. |
| `timing_uncertainty_seconds` | number | 1-sigma timing uncertainty of this pair: `0` for two sensors of one node (one clock); for a cross-node pair the two nodes' timing uncertainties in quadrature, `sqrt(u_a^2 + u_b^2)`. A node's uncertainty is its clock assessment (largest of class default, holdover error, measured residual, step penalty); a node without one is timed with `localization_clock_unknown_uncertainty_seconds`. The Python re-solve weights the pair by it and inflates covariance to match. |

**Published covariance.** The Rust SRP solver weights every pair equally;
`localization.position_covariance_m2` adds the clock offsets' effect on the
solved position, propagated through the solve's Jacobian (least-squares
sandwich `G R G^T`, `G = (J^T J)^-1 J^T` over the reference TDOAs). `R` is
the per-node correlated timing noise: node `k`'s offset (1-sigma = its
`clock_offset_std_s`) shifts every reference TDOA between node `k` and the
reference channel's node together, so each pair's variance is `u_pair^2` and
pairs sharing a node co-vary. This grows with geometric dilution (about r/b
laterally and r^2/b in range for a node spread b at range r), unlike a flat
per-axis term. A solve with only same-node pairs is unchanged.

**Node position term.** The covariance also carries each node's stated
`position_std_m` (owner decision: a hand-measured position is used as
entered, and its stated accuracy widens the error; it never excludes the
node). A rigid placement error `d ~ N(0, sigma^2 I)` moves every arrival at
that node's sensors by `-u_s . d / c` (`u_s` the unit vector from sensor `s`
toward the solved position), so like a clock offset it is correlated across
the node's pairs; it enters through the same sandwich, with `R` the
direction-dependent projection (`sigma^2 u_i . u_j / c^2` between two sensors
of one node). For a single-sensor node this equals a clock offset of
`sigma / c`; a solve whose sensors all sit on one node gains `sigma^2 I`
(the whole fix moves with the node). Every stated accuracy counts, whatever
the `position_source` (an operator's entry, a stationary estimate's spread,
a reported GPS accuracy); `null` adds nothing. The Python `python_cartesian`
re-solve adds the same term from `sensors[].position_std_m`, through its own
weighted pair rows (`minimappr/core/node_position_covariance.py`; shared
implementation in Rust `minimappr-core/src/tdoa_node_position_covariance.rs`,
pinned by `tests/fixtures/node_position_covariance_parity_cases.json`). The
Python-ingest path adds it from the node registry's accuracy, which follows
the geometry push (operator override, else stationary estimate).

**Clock term of the Python solves.** The Cartesian re-solve and the
Python-ingest solves (`localization.py`, `advanced_localization.py`, and the
bearing solve of `onset_cluster_refinement.py`) add the shared-clock term of
`minimappr/core/clock_correlation_covariance.py`. Their pair weights already
hold each pair's clock variance, so the term adds only the correlation between
pairs. A caller must put the clock in its weights: the term is scaled by the
weighted misfit, and with weights that omit the clock that misfit counts it a
second time. A solve on one node states no clock and is unchanged. Not
covered: the planar solve (`localize_2d`) and the onset clusters' multi-node
position fit. The Rust onset clustering states no clock error at all.

## 9. Example `solve_provenance`

```json
{
  "schema_version": 2,
  "solve_id": "solve-3f2a",
  "attempt_kind": "event_trigger_absolute_rms",
  "buffer_scope": "automatic_site_cluster",
  "cluster_id": "auto-gps",
  "reporting_node_id": "planar-a",
  "node_local_routing_reason": null,
  "coordinate_frame": {
    "frame_id": "site-7",
    "kind": "site_enu",
    "origin": {"lat": 45.0, "lon": -93.0, "alt_m": 250.0},
    "projection": "flat_wgs84_series"
  },
  "layout_revision": 12,
  "geometry_push_revision": 3,
  "sensors": [
    {"sensor_id": "planar-a:ch0", "node_id": "planar-a", "node_channel_index": 0,
     "position_m": [1.0177, 2.0177, 1.5], "sample_rate_hz": 16000,
     "position_source": "operator_override", "position_std_m": 0.05,
     "clock_source": "gps_locked", "clock_domain": "utc", "clock_offset_std_s": 1e-6},
    {"sensor_id": "planar-a:ch4", "node_id": "planar-a", "node_channel_index": 4,
     "position_m": [1.0, 2.0, 1.5], "sample_rate_hz": 16000,
     "position_source": "operator_override", "position_std_m": 0.05,
     "clock_source": "gps_locked", "clock_domain": "utc", "clock_offset_std_s": 1e-6},
    {"sensor_id": "point-b:ch0", "node_id": "point-b", "node_channel_index": 0,
     "position_m": [6.0, 0.0, 1.5], "sample_rate_hz": 16000,
     "position_source": "reported_gps", "position_std_m": null,
     "clock_source": "ntp_disciplined", "clock_domain": "utc", "clock_offset_std_s": 0.002}
  ],
  "active_sensor_indices": [0, 1, 2],
  "excluded_sensors": [],
  "excluded_pairs": [
    {"sensor_index_a": 0, "sensor_index_b": 2, "reason": "timeline_residual_over_limit"},
    {"sensor_index_a": 1, "sensor_index_b": 2, "reason": "timeline_residual_over_limit"}
  ],
  "node_timing": [
    {"node_id": "planar-a", "time_quality": "gps_locked", "clock_offset_std_s": 1e-6,
     "timeline_residual_ns": 1200, "last_timestamp_step_ns": null, "timestamp_step_count": 0,
     "timeline_step_reanchor_count": 0, "timeline_drift_slew_count": 0},
    {"node_id": "point-b", "time_quality": "ntp_disciplined", "clock_offset_std_s": 0.002,
     "timeline_residual_ns": 15000000, "last_timestamp_step_ns": -21000000, "timestamp_step_count": 1,
     "timeline_step_reanchor_count": 0, "timeline_drift_slew_count": 2}
  ],
  "window_center_time_ns": 1764000000016000000,
  "window_seconds": 0.032,
  "solve_sample_rate_hz": 16000,
  "detector_family": "broadband"
}
```

### 9.1 `onset_cluster`

Present only when `attempt_kind` is `onset_cluster`. One analysis window
yields one solve (own `solve_id`) per reported cluster; siblings share
`analysis_window_id`, which attribution and label reconciliation group by.
Pinned by the Rust test `onset_cluster_provenance_round_trips_field_for_field`.

```json
"onset_cluster": {
  "cluster_id": "onset-window-81c2#1",
  "analysis_window_id": "onset-window-81c2",
  "cluster_index": 1,
  "sibling_cluster_count": 2,
  "status": "accepted",
  "onset_time_ns": 1764000000412000000,
  "member_count": 5,
  "independent_onset_count": 3,
  "band_min_hz": 2800.0,
  "band_max_hz": 4100.0,
  "analysis_window_start_ns": 1764000000016000000,
  "analysis_window_end_ns": 1764000001516000000,
  "loudest_node_id": "planar-a"
}
```

| Field | JSON type | Meaning |
|---|---|---|
| `cluster_id` | string | Unique per cluster: the window id, `#`, the cluster index. |
| `analysis_window_id` | string | Shared by the window's sibling clusters. |
| `cluster_index` | integer | Position among the window's reported clusters (0-based). |
| `sibling_cluster_count` | integer | Clusters the window reported, this one included. |
| `status` | enum string | `accepted`, `tentative` or `echo` (Python `ClusterStatus`). |
| `onset_time_ns` | integer | Packet-derived time of the cluster's earliest led onset. |
| `member_count` | integer | Onset frames clustered into this source. |
| `independent_onset_count` | integer | Onsets this cluster led itself (echo / persistence evidence). |
| `band_min_hz`, `band_max_hz` | number | The cluster's onset band. |
| `analysis_window_start_ns`, `analysis_window_end_ns` | integer | The analysis window's span on the packet timeline. |
| `loudest_node_id` | string, nullable | Node to classify from. |

An `onset_cluster` solve is the cluster's own refined position
(`localization.attempted_algorithm` / `resolved_algorithm` `onset_srp`), so
its window fields mean something else than on an SRP solve:

- `window_center_time_ns` = `onset_cluster.onset_time_ns` (the stored
  observation time is the cluster's onset, not a window centre);
- `window_seconds` = the whole analysis span
  (`analysis_window_end_ns - analysis_window_start_ns`);
- `localization.pair_tdoas` is empty, so no Python re-solve replaces the
  position (Python direct publishes its own cluster products the same way).

Rebuilding the span as centre +- `window_seconds`/2 lands half a span early;
read `analysis_window_start_ns` / `_end_ns` instead
(`minimappr-ingest-sidecar/src/onset_cluster_manifest_fanout.rs`, fixture
`tests/fixtures/onset_cluster_fanout_cases.json`).

### 9.2 Family solve windows

Where an event solve's node-local window sits, before the cross-node event
span grows it (section 12). One rule on both paths: sidecar
`family_event_solve_window_placement` (`localization_event_onset.rs`) and
`take_sustained_narrowband_solve_window`; Python
`core/python_ingest_detector_family_solve.py` with
`DetectorFamilyTriggerOpening.solve_window`. The family is the trigger's
(`detector_family`); its policy (section 3.8) gives `solve_window_seconds`
(`null` = the global window) and `solve_span_policy`.

| Family (default policy) | Window | Placement |
|---|---|---|
| `broadband` (`fixed_window`, global window) | global window | Sidecar: starts at the onset the trigger frame located (first 5 ms block at the level the frame had to clear over its noise floor; needs the sidecar relative trigger, on by default), so the window holds the event, not pre-onset noise. Python direct keeps its trigger-frame placement. |
| `impulse` (`onset_centred`, 0.04 s) | 0.04 s | Centred on the impulse onset (the loudest short block's onset), so a 30 ms shot is not diluted by noise. |
| `sustained_narrowband` (`trigger_open_to_close`, max 4 s) | open to close of the call, at most `max_solve_span_seconds` | The call's span, so cross-node correlation covers the whole call; every covered sensor solves (no broadband energy selection). |
| `continuous_source` (`fixed_window`, 0.25 s) | 0.25 s | Ends at the end of the frame the cadence fired on (`continuous_source_cadence_solve_center_time_ns`); no onset. |

Without a located onset, without a trigger, or with the coverage wait off,
a window keeps the buffered placement (ending at the trigger frame) at the
family's length. `window_seconds` on the provenance is the placed window
(grown by the cross-node span when the layout needs it).

**Cadence solves** (`continuous_source_cadence`, plan 2D,
`localization_continuous_source_cadence_enabled`, default off): while the
buffer's trigger is open (the broadband level condition with its cooldown
ignored, the relative trigger's floor excess, or an open sustained call on
that gate), the sidecar opens one solve every policy `cadence_seconds`
(0.5 s) under its own gate key (`@detector_family=continuous_source`), so it
never consumes the broadband cooldown; a broadband or earlier-family solve on
the same frame re-phases the cadence grid instead of stacking. Python direct
ingest runs the same scheduler (`core/continuous_source_cadence.py`, fixture
`tests/fixtures/continuous_source_cadence_cases.json`). A cadence solve is
never remembered for covering renders and never gets an event clip; with
`classifier_continuous_clip_enabled` a rate-limited cadence solve gets a
continuous clip (`clip_kind` `continuous`, section 13). Track rules: 3.1.

## 10. Geometry push

`POST /api/v1/dsp/geometry` (milestone 1 / R2), and the same body at sidecar
launch in env `MINIMAPPR_SITE_GEOMETRY_JSON`. A malformed launch value fails
sidecar startup.

```json
{
  "site_frame_id": "site-7",
  "geometry_push_revision": 3,
  "site_origin": {"lat": 45.0, "lon": -93.0, "alt_m": 250.0},
  "projection": "flat_wgs84_series",
  "node_placements": {
    "planar-a": {"position_m": [1.0, 2.0, 1.5], "position_std_m": 0.05,
                 "placement_source": "operator_override",
                 "body_to_world_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]},
    "point-b":  {"position_m": [6.0, 0.0, 1.5], "position_std_m": 0.4,
                 "placement_source": "stationary_estimate"},
    "planar-c": {"placement_source": "operator_override",
                 "body_to_world_quaternion_wxyz": [0.9537, 0.0, 0.0, 0.3007]}
  }
}
```

| Field | JSON type | Meaning |
|---|---|---|
| `site_frame_id` | string | Echoed as `coordinate_frame.frame_id` on solves that use this push. |
| `geometry_push_revision` | integer | Echoed as `geometry_push_revision`. |
| `site_origin` | `{lat, lon, alt_m}` | Origin of the site ENU frame. |
| `projection` | enum string | Section 3.4; must be the projection Python's `LocalCoordinateFrame` uses. |
| `node_placements` | object keyed by `node_id` | Node origins in site ENU metres. |
| `node_placements.*.position_m` | `[x, y, z]`, optional | Node origin (the point its body offsets are measured from). Omitted = orientation-only placement (below). |
| `node_placements.*.position_std_m` | number, optional | 1-sigma accuracy of `position_m`; only with `position_m`. |
| `node_placements.*.placement_source` | `operator_override` \| `stationary_estimate` | Becomes the sensors' `position_source` (when `position_m` is set). |
| `node_placements.*.body_to_world_quaternion_wxyz` | `[w, x, y, z]`, optional | Body -> world rotation; key omitted = identity in an entry with a position or with `operator_orientation_override`, else the packet's reported orientation. Python spells an operator override of zero out as `[1, 0, 0, 0]`. |
| `node_placements.*.operator_orientation_override` | bool, optional | `true` when the rotation is an operator orientation override (key omitted = `false`). Alone it is a valid entry and means level: the identity replaces the packet's orientation. With `reported_position_fix_enabled`, Rust first undoes the `baked_heading_deg` the packet's `0x0080 position_fix` section reports, so the heading is not applied twice (plan 4I). |
| `node_placements.*.sensor_offsets_m` | `[[x, y, z], ...]`, optional | Operator body-frame mic offsets in channel order (`overrides.sensor_offsets_m`); they replace the packet's `node.sensor_offsets_m` before the node's array gate, routing and placement. Applied only when the count equals the packet's channel count, else the packet's offsets stay. With it, no baked heading is undone (the offsets are not the firmware's). Key omitted = the packet's offsets. |
| `node_placements.*.sensor_polarity` | `[1 \| -1, ...]`, optional | Per-channel polarity (`overrides.sensor_polarity`); a `-1` channel's samples are negated at ingest, before preprocessing, the buffers and the `raw_audio_frame` Python receives. Applied only at a matching channel count. Python sends it only when at least one entry is `-1`. Key omitted = no channel flipped. |
| `node_placements.*.mount_height` | `near_ground` \| `elevated`, optional | Where the operator says a planar array hangs (`overrides.mount_height`): `near_ground` means sound comes from above the horizontal through the array, `elevated` from below; on a tilted board it decides only between images on opposite sides (`RANGE_PROJECTION_CONTRACT.md`, D7). An elevated board needs it: unset, both ingest paths use the site default `upper`. Wins over the packet's `node.half_space` and `localization_planar_half_space`, for a `sirith_planar` node only; like them it acts only on a solve of one node alone. Python sends it for planar nodes only. Key omitted = unset. |
| `node_temperature_overrides_c` | object keyed by `node_id`, optional | Operator air temperature (°C, finite, -40..60) per node, independent of placement. A solve whose eligible sensors all belong to overridden nodes uses the mean of those overrides as its temperature (humidity unchanged); otherwise the environment reading stands. Shared fixture `tests/fixtures/node_temperature_override_cases.json`. Key omitted = none. |

**Orientation-only placement**: an entry with `body_to_world_quaternion_wxyz`
and no `position_m` means "position from the node's reported GPS, rotation from
this entry". Python sends one (`placement_source` `operator_override`) for a
node whose operator pinned its mount orientation but neither its position nor
a settled stationary estimate; packets carry no reliable orientation, so
without it the override never reached Rust. The sensors' `position_source` is
then `reported_gps` (or the node is untrusted, as with no entry at all).

**Array-overrides-only placement**: an entry with any of `sensor_offsets_m`,
`sensor_polarity` and `mount_height` but neither `position_m` nor a quaternion
is valid. It changes only the node's array (offsets, polarity, side); position and rotation
resolve exactly as with no entry (reported GPS, reported orientation, or
untrusted). On any other entry these keys ride alongside. Python sends the
first two only when each covers every channel the node reported
(`reported_sensor_offsets_m`), the same rule its registry applies
(`core/node_override_application.py`), so both ingest paths solve on the same
array; a node without these overrides gets the same entry, byte for byte, as
before the keys existed. An entry holding only `mount_height` also carries
`sensor_polarity: [1]`, a no-op: a sidecar built before `mount_height` ignores
that key and would refuse the entry (and the launch) as empty.

Semantics: the body is a **full snapshot**. A node missing from
`node_placements` loses any earlier pushed placement and falls back to GPS.
Rust uses raw GPS only for nodes with no pushed placement. A solve already
parked or queued keeps the layout snapshot taken at its trigger; later solves
use the new geometry and a higher `layout_revision`.

Response:

```json
{"site_frame_id": "site-7", "applied_geometry_push_revision": 3, "node_placement_count": 2}
```

Status codes: `200` applied; `409` when `geometry_push_revision` is lower
than the applied one (an equal revision is accepted as a full replace), body
`{"error": "stale_geometry_push_revision", "detail", "applied_geometry_push_revision"}`;
`422` for a malformed or invalid body (`invalid_site_geometry_body` /
`invalid_site_geometry`: empty `site_frame_id`, origin out of range,
non-finite `position_m`, negative `position_std_m`, zero or non-finite
quaternion, an entry with none of `position_m`, a quaternion,
`sensor_offsets_m`, `sensor_polarity` or `mount_height`, an unknown
`mount_height`, empty or non-finite
`sensor_offsets_m`, an empty `sensor_polarity` or one with an entry other
than 1 / -1, or
`position_std_m` without `position_m`). The revision is held in sidecar memory only, so a Python process
that restarts while the sidecar keeps running must read `GET` first and push
above the applied revision.

`GET /api/v1/dsp/geometry` reports what a solve started now would use:

```json
{"coordinate_frame": {"frame_id": "site-7", "kind": "site_enu",
                      "origin": {"lat": 45.0, "lon": -93.0, "alt_m": 250.0},
                      "projection": "flat_wgs84_series"},
 "applied_geometry_push_revision": 3, "node_placement_count": 2}
```

Placement resolution per node: pushed placement with `position_m` (its
`position_std_m` and quaternion) > raw GPS projected into the frame in effect
(`position_std_m` null, the orientation-only placement's quaternion if one is
pushed, else the node's reported orientation) > untrusted
(`node_position_untrusted_no_override`) for a `fallback_static` source
(`gps_fallback` / `static` / `fallback_static`) or no fix at all. An untrusted
node solves node-local with that `node_local_routing_reason`, and leaves the
automatic cluster if it was in it. Every automatic-cluster route re-places every
member in the frame in effect, so a push (or a GPS move) changes the whole
layout at once and bumps `layout_revision`.

**Reported position fix** (`reported_position_fix_enabled`, default off, plan
4I; Rust `reported_position_fix.rs`, Python `core/reported_position_fix.py`,
fixture `tests/fixtures/reported_position_fix_policy_cases.json`). When a
packet carries the MMB3 `0x0080 position_fix` section (decoded into node
metadata `reported_position_fix`), the "raw GPS" step above reads the
section instead of the legacy f32 header: its f64 lat/lon, 1-sigma
`position_std_m` = max(`h_acc_m`, HDOP x `position_fix_gps_uere_m`), and a
section with the has-fix bit clear leaves the node untrusted whatever the
header says (Python shows it unplaced instead of at the shared fallback
coordinate). A pushed `stationary_estimate` spread is floored at
`position_fix_stationary_std_floor_m`; Python also keeps fixes with sigma
over `position_fix_kde_admission_max_sigma_m` out of the stationary
estimate. Under an `operator_orientation_override` the heading the firmware
baked into its offsets is undone first. Authority order stays operator
override > stationary estimate > reported GPS > untrusted. Off, or no
section, every path is the legacy one.

Rotation convention: R is the matrix of Python `orientation_rotation_matrix`
(`minimappr/spatial_audio/geometry.py`, Rz(yaw) Ry(pitch) Rx(roll), world =
R x body), expressed as a unit quaternion (w, x, y, z). A pure yaw of `psi`
is `[cos(psi/2), 0, 0, sin(psi/2)]`.

## 11. Sidecar configuration env (Rust-forwarded Settings keys)

Settings key `foo` is forwarded as env `MINIMAPPR_FOO`
(`minimappr/ingest_sidecar_runtime.py`). Rust parses them in
`minimappr-ingest-sidecar/src/localization_solve_config.rs`; its clap defaults
must equal the Python `Settings` defaults.

| Env | Type | Rust default |
|---|---|---|
| `MINIMAPPR_LOCALIZATION_MAX_SOLVE_SENSORS` | integer | `16` |
| `MINIMAPPR_LOCALIZATION_MIN_PAIR_BASELINE_M` | float | `0.02` |
| `MINIMAPPR_LOCALIZATION_PAIR_MIN_COVERED_FRACTION` | float | `0.85` |
| `MINIMAPPR_LOCALIZATION_PAIR_COVERAGE_GAP_DILATION_SECONDS` | float | `0.0` |
| `MINIMAPPR_LOCALIZATION_CROSS_NODE_MAX_TIMELINE_RESIDUAL_SECONDS` | float | `0.010` |
| `MINIMAPPR_LOCALIZATION_CLOCK_CLASS_UNCERTAINTY_SECONDS` | JSON object `{time_quality: seconds}` | `{"gps_locked":1e-6,"gps_holdover":1e-4,"ntp_disciplined":0.002,"free_running":0.05}` |
| `MINIMAPPR_LOCALIZATION_CLOCK_UNKNOWN_UNCERTAINTY_SECONDS` | float | `0.005` |
| `MINIMAPPR_LOCALIZATION_TIMESTAMP_STEP_THRESHOLD_SECONDS` | float | `0.002` |
| `MINIMAPPR_LOCALIZATION_TIMESTAMP_STEP_RECOVERY_HOLDOFF_SECONDS` | float | `30.0` |
| `MINIMAPPR_LOCALIZATION_CLOCK_PAIR_WEIGHTING_ENABLED` | bool (`true`/`false`) | `false` |
| `MINIMAPPR_LOCALIZATION_TRIGGER_NOISE_FLOOR_RELATIVE_ENABLED` | bool (`true`/`false`) | `true` |
| `MINIMAPPR_LOCALIZATION_TRIGGER_NOISE_FLOOR_RELATIVE_DB` | float | `8.0` |
| `MINIMAPPR_LOCALIZATION_TRIGGER_MEDIAN_CHANNEL_LEVEL_ENABLED` | bool (`true`/`false`) | `true` |
| `MINIMAPPR_LOCALIZATION_TRIGGER_CROSS_CHANNEL_SIMILARITY_ENABLED` | bool (`true`/`false`) | `true` |
| `MINIMAPPR_LOCALIZATION_SOLVER_FLOOR_RELATIVE_DB` | float | `3.0` |
| `MINIMAPPR_LOCALIZATION_SENSOR_REGISTRY_STALE_SECONDS` | float | `120.0` |
| `MINIMAPPR_LOCALIZATION_COVERAGE_DELIVERY_MARGIN_SECONDS` | float | `1.0` |
| `MINIMAPPR_LOCALIZATION_EVENT_SPAN_CLOCK_MARGIN_SIGMA` | float | `3.0` |
| `MINIMAPPR_LOCALIZATION_EVENT_SPAN_MAX_CROSS_NODE_LAG_SECONDS` | float | `10.0` |
| `MINIMAPPR_LOCALIZATION_COVERAGE_MAX_PENDING_PER_BUFFER` | integer | `8` |
| `MINIMAPPR_LOCALIZATION_CROSS_NODE_CLOCK_MARGIN_SIGMA` | float | `3.0` |
| `MINIMAPPR_LOCALIZATION_CROSS_NODE_CLOCK_MARGIN_MAX_SECONDS` | float | `0.1` |
| `MINIMAPPR_SITE_GEOMETRY_JSON` | JSON (section 10) | unset |

The clock-class map **replaces** the default map (no merge); a class missing
from it uses `MINIMAPPR_LOCALIZATION_CLOCK_UNKNOWN_UNCERTAINTY_SECONDS`. Every
value must be finite and >= 0 or the sidecar refuses to start.

Use-case plan 0A keys (`minimappr/core/detector_family_settings.py`; Rust
`minimappr-ingest-sidecar/src/detector_family_config.rs`). Every default is
off / today's behaviour; a policy JSON that does not resolve stops sidecar startup.

| Env | Type | Rust default |
|---|---|---|
| `MINIMAPPR_LOCALIZATION_DETECTOR_FAMILY_POLICIES` | JSON object `{family: partial policy}` (section 3.8) | `{}` |
| `MINIMAPPR_LOCALIZATION_IMPULSE_FAMILY_ENABLED` | bool | `false` |
| `MINIMAPPR_LOCALIZATION_SUSTAINED_NARROWBAND_FAMILY_ENABLED` | bool | `false` |
| `MINIMAPPR_LOCALIZATION_CONTINUOUS_SOURCE_CADENCE_ENABLED` | bool | `false` |
| `MINIMAPPR_CLASSIFIER_EVENT_CLIP_ENABLED` | bool | `false` |
| `MINIMAPPR_CLASSIFIER_EVENT_CLIP_SECONDS` | float | `3.0` |
| `MINIMAPPR_CLASSIFIER_EVENT_CLIP_PRE_ONSET_SECONDS` | float | `0.5` |
| `MINIMAPPR_CLASSIFIER_EVENT_CLIP_MIN_INTERVAL_SECONDS` | float | `0.5` |
| `MINIMAPPR_CLASSIFIER_SCORE_POOLING` | `mean` / `max_over_frames` / `per_segment` | `mean` |
| `MINIMAPPR_LOCALIZATION_RECENT_EVENT_SOLVE_LEDGER_MAX_ENTRIES` | integer | `16` |
| `MINIMAPPR_ONSET_CLUSTERING_CONFIG_JSON` | JSON: Python `Settings.onset_srp_clustering_config()` as a dict | unset (= the `onset_*` defaults, clustering off) |

`MINIMAPPR_ONSET_CLUSTERING_CONFIG_JSON` carries every `onset_*` Settings key
in one variable (`minimappr/core/onset_clustering_sidecar_forwarding.py` to
`minimappr-ingest-sidecar/src/onset_clustering_launch_config.rs`); its keys
are the `OnsetSrpClusteringConfig` field names, which equal
`minimappr_core::onset_clustering::OnsetClusteringConfig` plus `enabled`,
`analysis_pre_trigger_seconds`, `analysis_post_trigger_seconds`,
`buffer_wait_max_seconds` and `dedupe_ttl_seconds`.

Later use-case plan keys forwarded the same way (`MINIMAPPR_<KEY_UPPER>`;
defaults as in `Settings`, all read at sidecar spawn, so a PATCH reports
`restart_required`):

| Env | Type | Default | Plan / module |
|---|---|---|---|
| `MINIMAPPR_ONSET_ATTRIBUTION_ENABLED` | bool | `false` | 1F: the helper returns segment rows on every render, for time-bound label fan-out (`detector_family_config.rs`) |
| `MINIMAPPR_CLASSIFIER_RENDER_HIGH_BAND_REFERENCE_MIC_ENABLED` | bool | `false` | 1H: reference mic above the alias cutoff |
| `MINIMAPPR_LOCALIZATION_TRIGGER_SHORT_BLOCK_EXCESS_ENABLED` / `_SHORT_BLOCK_SECONDS` | bool / float | `false` / `0.005` | 2A: short-block sub-decision (implied by the impulse family) |
| `MINIMAPPR_LOCALIZATION_TIMELINE_RATE_FIT_ENABLED` | bool | `true` | 4F: fitted-rate timeline (section 7) |
| `MINIMAPPR_CLASSIFIER_CONTINUOUS_CLIP_ENABLED` / `_MIN_INTERVAL_SECONDS` | bool / float | `false` / `2.0` | 3E: continuous clips (`detector_family_config.rs`) |
| `MINIMAPPR_CLASSIFIER_RENDER_F32LE_ENABLED` | bool | `false` | 4E: classifier render and helper audio as f32le |
| `MINIMAPPR_RAW_AUDIO_FRAME_PCM24LE_ENABLED` | bool | `false` | 4E: `raw_audio_frame` manifests as packed pcm24le |
| `MINIMAPPR_SHARED_SOUND_SPEED_ENABLED` | bool | `false` | 4J: no-environment speed from the shared model (344.04 instead of 343.2) |
| `MINIMAPPR_REPORTED_POSITION_FIX_ENABLED` | bool | `false` | 4I: placement from the `0x0080` section (section 10) |
| `MINIMAPPR_POSITION_FIX_GPS_UERE_M` | float | `5.0` | 4I: HDOP x UERE sigma |
| `MINIMAPPR_POSITION_FIX_STATIONARY_STD_FLOOR_M` | float | `0.5` | 4I: floor on a pushed stationary estimate's spread |

## 12. Geometry-derived event span, coverage wait and cooldown

One sound reaches every node within `baseline / c` of the first, whatever the
source range. So the largest cross-node baseline of the solve's layout, not a
fixed cap, sets three things. Both paths use the same rules
(`minimappr-core/src/localization_event_timing.rs`, mirrored in
`minimappr/core/localization_event_timing.py`). Both are pinned by
`tests/fixtures/localization_event_timing_vectors.json`.

- **Lag** = largest distance between solve-eligible sensors on different
  nodes / c. It is bounded by `localization_event_span_max_cross_node_lag_seconds`
  (10 s, about 3.4 km of baseline; a memory and latency safety bound) and by
  what the sensor buffer holds. No clock margin is added: GCC-PHAT searches
  each pair only to its own `baseline / c` (`gcc_phat::pair_max_tau_s`), so
  audio past that lag cannot move a peak.
- **Event span** (`window_seconds`) = the node-local window, grown by the lag
  beyond half that window on each side and centred on the trigger. A
  node-local layout, a short baseline, or the coverage wait switched off
  keeps the node-local window. Python ingest triggers at the end of a frame, not
  at the onset, so across nodes its broadband span ends half a window after the
  last possible arrival (`python_ingest_event_span.py`).
- **Coverage-wait cap** = lag + `localization_coverage_delivery_margin_seconds`
  (1 s: the delivery skew between nodes; with no cross-node lag this is the
  old fixed 1 s). Each parked window carries its own cap. The sidecar holds up
  to `localization_coverage_max_pending_per_buffer` (8) parked solves per
  cluster buffer. On a km network a new trigger can open every cooldown while
  earlier ones still wait for the far node; one more parked solve dispatches
  the oldest (`superseded`).
- **Same-event window (trigger cooldown).** A trigger on node B is the same
  event as the last dispatched trigger, on node A, while |t_B - t_A| <
  `trigger_cooldown_seconds` + distance(A, B) / c +
  `localization_event_span_clock_margin_sigma` x RSS(clock uncertainty of A
  and B). This holds in either order. Onsets are stamped by each node's own
  clock, so the clock margin belongs here.
  - A far node's onset of an event never opens a second solve, and never
    supersedes the parked solve that waits for its audio.
  - A second event on the same node still waits only the plain cooldown.
  - Two onsets on different nodes closer than their travel time cannot be told
    apart by timing; the first solve's span already reads both.
  - The sidecar keys this per cluster buffer; Python ingest keeps one
    site-wide last trigger (`core/ingest_same_event_gate.py`).
  - `trigger_cooldown_seconds` = 0 still switches the cooldown off entirely.
- **Explicit override.** `localization_coverage_total_cap_seconds` > 0 sets
  the cap and also bounds the lag, which is the pre-derivation behaviour. The
  default `0` derives it.
- **Buffer.** Both runtimes raise `max_sensor_buffer_seconds` to at least
  node-local window + 2 x the safety bound + the delivery margin (about 21 s).
  The span the safety bound allows is therefore always buffered. The 32 s
  default already exceeds it.

A span reaches a full lag before the trigger, so right after start-up (less
than a lag of history buffered) a km network's first events solve without the
far nodes, which are excluded with `coverage_below_threshold`.

### Far-source limiter audit (2026-11-25)

Every limit a far source (for example a gunshot 2 km from a single tetra or a ~10 m cluster) meets between admission and storage, and whether the km-range change moved it.

| Where | Limiter (value) | Changed? |
|---|---|---|
| `localization_overhaul_config.py`, `srp_phat.rs` far-field fit | `localization_far_field_max_range_m` 1000 m | Yes, 5000 m |
| `fusion_node.py` `_localization_position_is_reportable` | `localization_max_range_m` 1200 m (fix → omni) | Yes, 6000 m; kept as the bogus-solve guard |
| `fusion_node.py` | hard-coded 5 km distance from origin | Removed; the array-centroid check remains |
| `radial_range_refinement.py` (+ Rust oracle) | radius doubled with no ceiling (10⁸–10⁹ m) | Yes: stops at the far-field envelope, `range_asymptotic`, radial σ ≥ radius |
| `fusion_node.py` covariance clamp | σ ≤ max(r, 30 m) around the 50 m placeholder; 1000 m ceiling | Yes: envelope for unobservable-range modes; 5000 m ceiling |
| `tdoa_measurements.py`, `localization.py` | Python cross-node search capped at 0.35 s | Yes: the pair's baseline / c + 1 sample + min(sigma x combined clock 1-sigma, cap) (`pair_search_window.py`/`.rs`, both languages; sigma 0 disables the margin, `localization_cross_node_tdoa_enabled` off holds Python cross-node pairs to `max_tau_s`) |
| `srp_phat.rs` `select_candidate` | 20 m / 100 m candidate tests from the site origin | Yes: from the array centroid |
| `srp_phat.rs` `grid_from_bounds` | walked every grid point (~10⁸ for a km cluster) | Yes: visits only kept points (same output) |
| `dsp_preprocess.rs` | fixed 343.2 m/s without temperature (Python 344.04) | Tried and reverted (flips E4 mixed-rate planar). Since plan 4J one model, `331.3 + 0.606 T + 0.0124 RH` (`minimappr-core/src/sound_speed.rs`, `core/sound_speed.py`, `tests/fixtures/sound_speed_cases.json`); `shared_sound_speed_enabled` (default off) makes the sidecar's no-environment speed 344.04. Still off: E4 `each_localize_alone` merges the planar into the tetra fix (TODO) |
| `actors/dsp_compute.rs` | sidecar `min_localization_confidence` 0.20 forces omni for asymptotic/boundary solves | No; TODO |
| impulse admission | frame RMS over a 100 ms upload: 30 ms impulse at 20 dB reaches ~6.5 dB < 8 dB trigger | No (needs an E7 false-trigger check); TODO |
| `cartesian_tdoa.py`, `srp_phat.rs` bearing cone | radial σ = max(4r, prior, 200 m) at the 50 m placeholder | No: honest as a bearing; TODO |
| `srp_phat.rs` | range unobservable beyond 10× aperture | No: genuine observability rule |
| `config.py` `association_max_gate_m` | 32 m: far fixes fragment into new tracks | No; TODO |
| `gcc_phat.rs` | pair search has no clock margin | No; TODO |
| `srp_layout/config.rs` | mesh polar grid outer radius 200 m | No; TODO |
| solver reference floor, relative trigger (8 dB), pair-admission minimum baseline, weak-range threshold, onset-SRP ranges | various | No: they reject bogus input or are off by default |

## 13. Classifier-render clip fields (use-case plan 0A)

`classifier_render` on a `classifier_render` manifest
(`ClassifierRenderManifestPayload`, Python
`minimappr/api/classifier_render_clip_contract.py`) may carry:

| Field | JSON type | Meaning |
|---|---|---|
| `clip_kind` | enum string | `survey` (the scheduled long render), `event` (a short clip around one event's onset, plan 1E) or `continuous` (a cadence clip, plan 3E). Omitted = `survey`. |
| `detector_family` | enum string | Family of the solve the clip belongs to (section 3.8). Omitted = `broadband`. |
| `clip_start_ns` | integer | Packet-derived time of the clip's first sample. Omitted = `render_start_ns`. |

Renders from before the event clips omit all three. An unknown value is a
contract violation (the manifest is rejected), never a silent default.

The classifier helper protocol (sidecar to `minimappr/sidecar_classifier_helper.py`)
has a v2 with optional score pooling and timed per-segment rows; its wire
shape is pinned by `tests/fixtures/classifier_helper_protocol_cases.json`
(`minimappr-ingest-sidecar/src/classifier_helper_protocol.rs`,
`minimappr/sidecar_classifier_helper_protocol.py`). The sidecar sends v2
fields only when it needs them, so a default request is byte-identical to v1.

## 14. Detection funnel counters (use-case plan 5B)

Both ingest paths count where a frame stops, per reason, with one shared
vocabulary (`tests/fixtures/detection_funnel_reason_vocabulary.json`, read by
the Rust and Python tests). Sidecar: `GET /api/v1/dsp/status` field
`detection_funnel` (`dsp_detection_funnel_counters.rs`, lock-free
enum-indexed atomics). Python direct ingest: trigger stage in
`IngestProcessor.trigger_funnel_snapshot()`
(`core/ingest_trigger_funnel_counters.py`), later stages in
`FusionMetrics.*_drops_by_reason`. `core/detection_funnel_view.py` merges
them into one view per stage (trigger from whichever path ingests;
localization/classification reasons summed by key; rules from Python).
Reason maps omit zero counts on both paths (absent = 0).

| Stage | Reason / kind | Rust sidecar | Python | Meaning |
|---|---|---|---|---|
| trigger opened | `event_trigger_*`, `continuous_source_cadence` | yes | yes | The `solve_provenance.attempt_kind` string. Sidecar counts at dispatch (or park); Python when the frame triggers (a full queue is `triggers_dropped_queue_full`). |
| trigger rejected | `below_gate` | yes | yes | Neither the absolute RMS gate nor the relative trigger cleared. |
| | `relative_trigger_warm_up` | yes | yes | As `below_gate`, while the node's relative floor was still warming up (relative trigger on). |
| | `different_sounds` | yes | yes | Loud enough, but the node's microphones did not hear the same sound (noise). |
| | `fewer_than_two_live_microphones` | yes | yes | Loud enough, but at most one of the node's three or more microphones is alive: a broken node, not noise. |
| | `same_event` | yes | yes | Inside the geometry-aware same-event window of the last trigger. |
| | `cadence_closed` | yes | no | Level opened but the buffer's localization cadence was closed (Python has no separate cadence). |
| | `single_point_node` | yes | no | Buffer has < 4 solve-eligible sensors; no trigger is evaluated (omni render). |
| | `receipt_time_buffer` | no | yes | Buffer timeline is server receipt time (no TDOA). |
| solve | `localization_solves_attempted` / `_usable` | yes | no | Attempted SRP solves (same definition as `total_localization_attempts`) and those resolving `srp_phat` at or above `min_localization_confidence`. |
| solve dropped | `no_window` | yes | yes | Same as Python `localization_drops_by_reason["no_window"]` (sidecar: also `total_window_underrun_drops`). |
| | `srp_phat_degraded_*` | yes | no | The solver's `resolved_algorithm` (e.g. `srp_phat_degraded_low_energy`: reference channel under the energy floor). A test pins every degraded string `srp_phat.rs` emits. |
| | `insufficient_channels`, `low_localization_confidence` | yes | no | The render `fallback_reason` strings of the same name. |
| | `unmapped_solve_outcome` | yes | no | A `resolved_algorithm` the table does not know yet (visible, never dropped). |
| | `position_out_of_range`, `buffer_lag_timeout`, ... | via Python | yes | Python's own localization drops; on the Rust path Python's render-localization gates still count here. |
| coverage wait | `localization_coverage_wait_stop_reasons` | yes | yes | Already shared (section 12); the view sums both. |
| classification | `queue_full`, `backlog_shed`, `classifier_channel_closed` | yes | no | Render handed off without labels: worker channel full, priority-queue shed, worker gone. Python's `classification_drops_by_reason` (e.g. `empty_classification`) is summed in. |

Granularity differs by design: Python evaluates the trigger per ingested
frame, the sidecar per buffered upload segment. Onset-cluster analysis
windows are counted by their own stage, not here.
