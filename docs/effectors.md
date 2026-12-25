# Effectors (PTZ cameras)

This page covers driver behavior and tuning. For the install extra and the endpoint list, see
the [README](../README.md): the "PTZ camera slew-to-track" feature, `pip install
"minimappr[full]"`, and the `/api/v1/nodes/{node_id}/effector/...` routes.

## Scope

- There are two camera drivers: ONVIF PTZ (`minimappr/core/effectors/onvif_ptz.py`) and
  Reolink's HTTP API (`minimappr/core/effectors/reolink_ptz.py`). A node becomes an
  effector when it has the `ptz_camera` capability. No other effector hardware has a
  driver yet.
- ONVIF support is the optional `onvif-zeep-async` dependency, from the `effector` or `full`
  extra. It is imported lazily, so a base install runs without it, and PTZ nodes report
  that the package is missing.
- There is no camera discovery. You set the camera by hand in the node's `transport`:
  `driver` (`onvif`, the default, or `reolink`), `host` (required), `port` (default `80`),
  `username`, `password`, and an optional `rtsp_url` (ONVIF only).
- The subsystem stays dormant until a PTZ node is registered. `effectors_enabled` is only a
  kill switch.

## Status, live view and credentials

- **Status is cached.** A background poll (`effector_status_poll_interval_seconds`, default
  `5.0`) asks each camera for its status. Node lists, status routes and broadcasts read the
  last answer, so a hung camera delays nothing. `failure_reason` is a short code such as
  `timeout`, `unreachable` or `login_rejected`.
- **Reconnect.** A failed connect is retried with a delay that doubles up to 5 minutes,
  because cameras lock an account after a few wrong passwords. Three failed status polls in
  a row rebuild the driver. The armed state survives this, but not a server restart or a
  change to `transport`.
- **Live view.** `GET .../effector/snapshot.jpg` serves a reduced frame from memory, shared
  by all viewers. Only `POST .../effector/snapshot` writes a file.
- **Credentials.** No API response contains `transport`. Logs drop URLs, tokens and
  passwords, and action failures return only a `failure_class`. The password is stored
  unencrypted in the database, so treat copies of the database as sensitive. The camera
  routes have no login check of their own: until they do, run a server that has a camera
  with `MINIMAPPR_HOST=127.0.0.1`.

## Reolink driver

Tested against an RLC-823S1, firmware v3.1.0.4885. It provides stills, live view, status,
manual control and click-to-center. **Aiming at a track or map point is refused with
`not_calibrated`**: the driver knows how far the camera turns, but not which way its zero
faces.

The camera only offers "start moving" and "stop", and reports its position in motor counts
about 0.3 s late. On the real camera, 16 test moves ended within 0.7 degrees of the target.
Most took 4 to 8 s, and the largest 10 s. `closed_loop_slew.py` predicts the arrival, stops early, waits for the
camera to rest, then corrects with short slow pulses to within 3 counts (0.7 degrees).
Measured with `scripts/probe_reolink_ptz.py --move`:

| | Value |
|---|---|
| Pan | 1600 counts per turn (0.225 degrees each), endless, wraps to 0; "right" counts up |
| Tilt | 25 to 460; "up" counts up |
| Shortest pulse | usually 2 to 5 counts |
| Speed | about 13 counts/s at the slowest, 165 at pan speed 20 |

- **The top flips the camera.** Holding "up" at tilt 460 turns it over and pan jumps half a
  turn. Targets end at 440, fast upward moves stop short, and a held "up" ends early.
- **It does not stop by itself.** Every move ends with a Stop. The driver also sends one at
  each connect and repeats an unconfirmed one at the next status poll. If the server is
  killed or the network drops during a move, the camera keeps turning until the server
  reaches it again. Tested on the camera: a restarted server stopped it as soon as it
  connected, and after a power cut the camera stayed still and was reconnected.
- The probe script turns the camera through its full range with `--move`, so someone must be
  beside it. Without `--move` it only reads.

The driver checks at connect, and then every 15 s, whether the camera would move by itself (person tracking,
patrol, or return to guard) and then refuses to move with `camera_moves_itself:<feature>`.
For person tracking, `bSmartTrack` is the switch. `aiTrack` names the tracking method and
stays `1` on this model even when tracking is off.

## Manual control and who may move the camera

| Route (`POST .../effector/...`) | What it does |
|---|---|
| `move` `{direction, speed, hold_id}` | Moves while it is repeated with the same `hold_id`, about every 0.3 s. Stops 0.9 s after the last repeat, or after 30 s. |
| `center` `{x, y}` | Turns so this point of the picture (fractions from the top left) is in the middle. |
| `stop` `{hold_id?}` | Stops now. Skips every queue, interlock and lookup. |
| `aim` `{track_id}`, `{target}` or `{ground_target}` | Aims at a track, a site position, or a map point (east, north). |

- **One move at a time.** A manual move replaces an automatic one, and automatic aiming then
  stays away for `effector_manual_hold_seconds` (default `120`). Stop also starts that hold.
- `move` and `center` follow arming, but not the rate limit or the no-go zones. Only the
  Reolink driver supports them.
- **Map points have no height.** The server uses the ground height under the camera: its
  position minus `capability_config.ptz_camera.height_above_ground_m`. Without either value
  the aim is refused (`camera_position_unknown`, `camera_height_unknown`).
- Changes to position, orientation, safety and `capability_config` reach a running camera
  at once and keep it armed. Only a `transport` change reconnects.

## Calibration (Reolink driver)

Until a camera is calibrated it refuses to aim at site positions (`not_calibrated`).
Set the camera's position first. Routes are under `/api/v1/nodes/{id}/effector/calibration`.

| Route | What it does |
|---|---|
| `POST /pointed-at` `{point: [east, north]}` | Quick: point the camera at something on the map, then send where it is. Sets the heading only, taking the mount as level. |
| `POST /survey` | Centers every AprilTag in the current picture, one after another, and records it. **Moves the camera.** |
| `POST /fit` `{tags: [{tag_id, position_m}], relative_to_camera}` | Fits the recorded tags to their measured positions and saves the result. |
| `GET`, `DELETE` | The calibration in use and the tags recorded so far; forget both. |

- **Tags** are family 36h11. `python scripts/make_april_tag_sheets.py tags.pdf` writes sheets
  for Letter or A4; print at 100%. Finding tags needs the `effector` extra (OpenCV).
- **How many.** One tag gives heading and tilt offset with no error check. Three also give the
  mount's lean. Use four to six, over at least half a circle and at different heights: then
  each tag's `error_deg_without_itself` shows a mismeasured one.
- **Where.** The camera looks at most 8 degrees below its base, so a tag 3 m away can be at
  most 0.4 m lower than the camera.
- **Measure with a tape**, to the tag's center. 10 cm at 3 m is 2 degrees, and it stays in
  every later aim.
- With too few or bunched tags the fit takes the mount as level and says so
  (`level_mount_reason`). Above 3 degrees average error it saves nothing and names the
  worst tag (`measurements_disagree:<tag>`).
- The result is stored in `capability_config.ptz_calibration`. Changing the camera's position,
  flip or mirror makes it outdated, and aiming is refused (`calibration_outdated:<what>`).
- Status then also reports `bearing_deg` (clockwise from north) and `elevation_deg`.
- The driver takes flip off to mean the camera hangs upside down. That case is tested only in
  calculation, not on a camera.

## ONVIF driver behavior

- **Move mode.** At connect, the driver picks the first move mode the camera supports, in
  reliability order: `AbsoluteMove`, then `RelativeMove` (a delta from the `GetStatus`
  position), then `ContinuousMove` with a computed timed `Stop`. Several Reolink models
  reject `AbsoluteMove` but always support `ContinuousMove`.
- **Snapshots.** The driver fetches the `GetSnapshotUri` HTTP URL. If the camera has no
  snapshot URI, it falls back to an ffmpeg single-frame grab from the RTSP stream.
  `capture()` writes the JPEG under `effector_snapshot_dir` (default
  `data/effector_snapshots`) and records it as a `node_artifacts` row linked to the
  triggering track or detection.
- **Error state.** The camera reports `error` when
  a move fails or `GetStatus` gets no answer. It returns to `idle` once `GetStatus` answers
  again.
- **Dwell, then return home.** After an automatic aim (not a manual one), the camera holds for
  `effector_slew_dwell_seconds` (default `10.0`; `0` disables the return). It then calls
  `GotoHomePosition`, or slews to the home bearing (pan 0, tilt 0) if the camera has no home
  preset. A newer slew cancels a pending return.

The `effector_*` settings can only be set through environment variables
(`MINIMAPPR_EFFECTOR_SLEW_DWELL_SECONDS`, and so on). They are not in the PATCH allowlist,
so `data/config.yml` ignores them.

## Safety interlocks

`EffectorManager._check_interlocks` (`minimappr/core/effectors/registry.py`) runs before
every movement command. It checks the node's `safety` block, which you edit with
`PATCH /api/v1/nodes/{node_id}/safety`:

| Check | Rejection | Config |
|-------|-----------|--------|
| Armed | `interlock:disarmed` | `require_arm_for_action` (default `false`); arm with `POST .../effector/arm` |
| Rate limit | `rate_limited` | `min_action_interval_seconds`; falls back to `effector_min_slew_interval_seconds` (default `3.0`) |
| No-go zones | `interlock:no_go_zone` | `no_go_zone_ids`: the slew is refused if the target point falls inside any listed zone |

A rejection returns a `REJECTED` execution result with the reason as `failure_class`, and is
logged at INFO. It is not written to a persistent audit log.
