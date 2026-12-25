# MinimapPR Beta Setup — Sirith Tetrahedral

Tested path for beta deployment with YAMNet + BirdNET classification and coyote
alerting on a Sirith tetrahedral node.

---

## Requirements

| Item | Requirement |
|------|-------------|
| Python | **3.11 or 3.12** (BirdNET 0.2.x requires <3.14; TensorFlow requires >=3.11) |
| Hardware | Sirith tetrahedral node (4-mic array), USB audio or I²S via ADAU7112 |
| OS | Linux (Raspberry Pi OS 64-bit recommended) or macOS for dev |

---

## Install

```bash
# 1. Create a Python 3.11+ virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install MinimapPR with the full beta stack (YAMNet + BirdNET)
pip install -e ".[full]"
# Installs: TensorFlow and BirdNET; YAMNet is bundled with MinimapPR.
```

> **Note:** TensorFlow downloads are large (~500 MB). On a Pi, use a machine with
> good bandwidth and copy the `.venv/` to the Pi, or build a wheel cache.

---

## Environment Variables

Create a `.env` file or export these before starting:

```bash
# --- Site geometry (required — replace with your actual coordinates) ---
export MINIMAPPR_SITE_ORIGIN_LAT=37.7749
export MINIMAPPR_SITE_ORIGIN_LON=-122.4194
export MINIMAPPR_SITE_ORIGIN_ALT_M=0.0
export MINIMAPPR_COORDINATE_MODE=flat        # flat = local XY (meters from origin)

# --- Classification (which models run is set in data/classifier_routing.json) ---
export MINIMAPPR_YAMNET_MIN_CONFIDENCE=0.25

# --- Localization (geometry_aware picks the tight-array algo for Sirith) ---
export MINIMAPPR_LOCALIZATION_STRATEGY=geometry_aware

# --- Config files (defaults ship in data/) ---
export MINIMAPPR_RULES_CONFIG_PATH=data/rules.json
export MINIMAPPR_CLASSIFIER_ROUTING_CONFIG_PATH=data/classifier_routing.json

# --- Optional: federation token if running multiple servers ---
# export MINIMAPPR_FEDERATION_AUTH_TOKEN=your-secret-token
```

> **Removed variables.** `MINIMAPPR_CLASSIFIER`, `MINIMAPPR_MODEL_CHAIN_CONFIG_PATH`, and
> `MINIMAPPR_RUNTIME_PROFILE` no longer exist and **startup fails loudly** if any of them is
> still exported — silently ignoring them would change which models run on live audio.
> Classification is now always-on per-context routing; see
> [docs/classifier_routing.md](docs/classifier_routing.md).

### Bird-Focused Test Mode

When you want to test bird detections without the YAMNet gate and without beamformed classification, use the built-in BirdNET omni profile instead:

```bash
export MINIMAPPR_BIRDNET_ENABLED=true
export MINIMAPPR_BIRDNET_TRIGGER_MIN_CONFIDENCE=0.05
export MINIMAPPR_CLASSIFICATION_AUDIO_SOURCE=omni
export MINIMAPPR_SKIP_LOCALIZATION_FOR_CLASSIFICATION=true
export MINIMAPPR_BIRDNET_CHUNKED_DISPATCH_ENABLED=true
export MINIMAPPR_BIRDNET_CHUNK_OVERLAP_SECONDS=2.0
export MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS=30.0
export MINIMAPPR_MAX_SENSOR_BUFFER_SECONDS=32.0
```

That group:
- classifies the omni mix rather than the beamformed render
- skips localization before classification
- uses a 30 s trailing clip, dispatched in overlapping chunks, instead of the short
  localization window

To take YAMNet out of the picture entirely, remove it from the `localized_render` context in
`data/classifier_routing.json`.

---

## Startup

```bash
source .venv/bin/activate
# From the repo root (so that data/ relative paths resolve correctly):
minimappr
# Or explicitly:
.venv/bin/python -m minimappr
```

Open `http://localhost:8080` in a browser. The COP UI shows:
- Live track table and map
- Detection feed
- **Alert feed** — coyote howl and other rule alerts appear here and as toasts

---

## Beta Config Files

Two checked-in configs in `data/` drive the beta behaviour:

| File | Purpose |
|------|---------|
| `data/classifier_routing.json` | which classifiers run per audio context, plus chain stages and triggers |
| `data/rules.json` | `coyote_alert`, `security_high_confidence`, `human_perimeter`, `gunshot_alert`, `drone_alert`, `help_me_alert` |

The shipped routing runs YAMNet + BirdNET on `localized_render`, BirdNET + `t3t4_alarm` on
`omni_continuous`, chains the drone head off YAMNet's embeddings, and triggers speech capture
(STT) on speech labels.

`data/rules.json` is hot-reloaded on change — no restart needed to tune rules.

> **Existing `data/rules.json` is not migrated.** The built-in `drone_alert` default now
> requires `"reporting_modalities": ["localized"]`, so an unlocalized omni "drone" label does
> not alert. A direction without a distance is enough ("Direction or position" on the rules
> page); `["position_only"]` requires a real position, which a one-node site rarely has.
> A box that already has a persisted `data/rules.json` keeps its old `drone_alert`
> rule. Add that line to the rule's `when` block by hand.
`data/classifier_routing.json` is read at startup only; **restart after editing it.**

---

## Production tuning

The defaults are what live sites run. Change one of these knobs only when its symptom
appears. A PATCHable key can go through `PATCH /api/v1/config` (persisted to
`data/config.yml`). Every key also has an env var: `MINIMAPPR_` plus the key in upper case.

```bash
# --- Classification lane throughput ---
# Skip beamform + inference once a (node, reporting window) has already emitted
# N localized detections. The storage dedupe would discard them anyway, after paying for
# the render (~89% of lane CPU on one live box). 0 disables. PATCHable, restart required.
export MINIMAPPR_FUSION_REPORT_WINDOW_LOCALIZED_EMISSION_CAP=3

# With drop-oldest backpressure, queue depth sets the latency floor (1024 was ~23 min of
# lag at live throughput; 64 bounds it to ~90 s). Keep it small. classification_window_seconds,
# drop_on_backpressure and fusion_backpressure_drop_policy are also restart-required.
export MINIMAPPR_FUSION_CLASSIFICATION_QUEUE_SIZE=64

# Default 2. Each extra BirdNET session costs ~125 MB RSS plus one TFLite subprocess;
# raise toward fusion_worker_count only on multi-core boxes. Restart required.
# export MINIMAPPR_BIRDNET_POOL_SIZE=2

# --- Multi-node sites (both default off) ---
# Pull extra sensors from nearby nodes into a localization window
# (relative_energy_floor 0.25, max_extra_sensors 4). PATCHable, restart required.
export MINIMAPPR_LOCALIZATION_CROSS_NODE_ADMISSION_ENABLED=true
# Windowed bearing triangulation across nodes. PATCHable live. Its 5 deg minimum bearing
# separation only resolves sources within ~11x the node spacing (~90 m for a 7.9 m baseline).
export MINIMAPPR_MULTI_NODE_BEARING_FUSION_ENABLED=true

# --- Drone false positives ---
# Extra drone-head gates if frame-fraction voting still lets ambient through (0.0 = off).
# Margin: a drone class must beat ambient's clip mean by this much. Min mean: floor on the
# reported clip-mean confidence. PATCHable; applied when the classifier is built (restart).
# export MINIMAPPR_DRONE_HEAD_AMBIENT_MARGIN=0.1
# export MINIMAPPR_DRONE_HEAD_MIN_MEAN_CONFIDENCE=0.5

# --- Geometry (env only) ---
# site_origin (default): a node that has never had a 3D GPS fix gets ENU z = site datum
# instead of the unmeasured GGA altitude. raw restores the legacy passthrough.
export MINIMAPPR_GPS_2D_ALTITUDE_MODE=site_origin
# obs_factor floor for bearing-observed solves (default 1.0). Compact-array covariance
# conditioning otherwise crushes healthy solves to ~0.002 confidence; 0.0 = legacy behavior.
export MINIMAPPR_LOCALIZATION_OBS_FACTOR_BEARING_FLOOR=1.0
```

In split-process deployments (`process_role=api`) the pipeline runs in a separate worker,
so every pipeline key needs a restart there. Tracking and texture-gate knobs are described
in [docs/tracking.md](docs/tracking.md) and
[docs/classifier_routing.md](docs/classifier_routing.md).

---

## Firmware Target

Node firmware target: **Sirith tetrahedral** (`firmware/nodes/sirith_tetrahedral`).

Flash and configure each node so that it POSTs audio frames to:
```
http://<server-ip>:8080/api/v1/ingest/frame
```
with the current `IngestFrameRequest` schema:
- `node.id`, `node.node_type`, `node.position_m`, and `node.sensor_offsets_m`
- `frame.start_time_ns`, `frame.sample_rate_hz`, `frame.channels`, `frame.encoding`, `frame.samples_b64`
- optional `frame.sequence`, `frame.toa_ns`, `frame.tor_ns`, and `frame.time_quality`
- optional `environment` payload for temperature and other environmental measurements

The checked-in firmware already targets this endpoint and schema.

---

## Running Tests

```bash
.venv/bin/python -m pytest tests/ --ignore=tests/test_soak_harness.py
```

The soak harness (`test_soak_harness.py`) requires a live backend and is excluded from CI.
