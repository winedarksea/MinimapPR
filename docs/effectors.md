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
manual control, click-to-center and, once [calibrated](#calibration-reolink-driver), aiming at
tracks and map points.

The camera only offers "start moving" and "stop", and reports its position in motor counts
about 0.3 s late. On the real camera, 16 test moves ended within 0.7 degrees of the target.
Aims of 20 to 175 degrees took 3.4 to 8.0 s, most of them about 6 s. `closed_loop_slew.py` predicts the arrival, stops early, waits for the
camera to rest, then corrects with short slow pulses to within 3 counts (0.7 degrees).
Measured with `scripts/probe_reolink_ptz.py --move`:

| | Value |
|---|---|
| Pan | 1600 counts per turn (0.225 degrees each), endless, wraps to 0; "right" counts up |
| Tilt | 25 to 460; "up" counts up |
| Shortest pulse | usually 2 to 5 counts |
| Pan speed 1, 6, 20, 32, 48, 64 | 13, 49, 175, 306, 501, 704 counts/s |
| Tilt speed 1, 2, 6, 10, 20, 32, 64 | 13, 18.5, 30, 49.5, 87, 138, 266 counts/s; speeds 2 and 10 from holds of 2 to 6.7 s |
| Start | the motor turns about 0.4 s after the request, when it is answered |
| Halt after a Stop | later the faster it turned: 0.1 s at pan speed 6, 0.4 s at 32, 0.6 s at 64 |
| Diagonal moves | work (`RightUp`, `LeftDown`); aiming does not use them |

- **The top flips the camera.** Holding "up" at tilt 460 turns it over and pan jumps half a turn.
- **One limit for every upward move**: a button, a click, an aim, a rule's cue, Follow, a calibration. The driver
  reckons with the highest tilt that is possible by now and orders the Stop so early that the camera rests at
  **450 or below, even when all the longest times come together** (`UpwardReachConfig`):

  | | slow (2) | normal (10) | fast (24) |
  |---|---|---|---|
  | No move starts above | 408 | 339 | 217 |
  | Stop ordered at the latest at | 419 | 367 | 277 |
  | Rests at the very highest | 450 | 450 | 450 |

  The way from the order to rest is 1.45 s at 1.15 times the measured speed: 0.1 s until the height is checked
  (every 0.05 s, plus a busy server), 1.15 s until the Stop is answered (356 Stops: median 0.33, longest 1.11 s) and
  0.2 s of turning on after that (longest seen 0.16 s). The bound holds as long as each of these is true, the motor
  is no more than 15 % faster than the table (fastest seen: 3 % at normal), it begins to turn at most 0.5 s before
  the start is answered (seen: 0.1 s), and the height it reckons with is right (next point). It ends below that
  nearly always: a usual Stop takes 0.4 to 0.6 s to rest.
  Above the start limit the answer is `near_the_top`; a slower speed goes higher.
- **An earlier version named 387 for normal speed, and the camera came to rest at 391.** 387 was where the Stop is
  ordered, not where the camera rests: the 0.42 s to the answer and the turning on, about 24 counts, were left
  out. That version allowed 1.0 s for them and would have rested at up to 449, 466 and 494 at the three speeds in
  the worst case, so normal and fast could have flipped the camera.
- **The highest possible tilt** is the last told one plus all upward travel that it may not show yet: since as long
  ago as the positions lag, which each first move after a rest of 5 s shows anew (until then 5 s), and since the
  told tilt last changed, unless it can already be the place where that move ended. Pan moves change nothing in it, and a move down lowers it only when a position shows
  that. After two accepted upward moves without any change in it the position counts as unknown.
- **Moving up by a button** reads the position first. If none comes within 1.5 s, the camera is not moved and the
  answer is `position_unknown`. A late answer alone ends no hold. A position older than 2.5 s, or one that lags
  more than about 1 s behind the ordered move, does.
- **Aims reach tilt 420** (81 degrees up). For a higher target the camera goes to between 410 and about 425 (450 in the worst case, like every move) and the
  answer is `target_above_safe_top`, not `COMPLETED`; Follow ends with it. Above about 220 an aim goes up in slower
  steps: in the simulation 100 to 400 takes 8.5 s instead of 4.7, 330 to 400 4.8 s instead of 2.6, and arrives as precisely.
- **What can still flip it**: a Stop that the camera obeys much later than measured (the slowest took 1.1 s), or that
  gets lost, while it moves up near the limit: in the simulation 2 s more at fast speed, 3 s at the others, two lost Stops at fast, or none that arrives. Somebody who moves the camera
  up with its own app at the same time: that shows only in the next answer. A position that begins to lag by seconds
  in the middle of a series of moves, or stands still from just when a Stop is under way.
- **Tried on the real camera** with this limit: highest tilt 423, see the table below. Not tried: upward moves at
  speed 32 (its aims used at most 20), rule cues above the top, and fast for long enough to measure its top speed.
- **Letting go before the start** still gives the shortest pulse, in each direction. A press on Stop, or a
  newer move, ends it without one. The first answer to a move comes when nothing speaks against the start any
  more, so a tap that moved nothing says why.
- **It does not stop by itself.** Every move ends with a Stop. The driver also sends one at
  each connect and repeats an unconfirmed one at the next status poll. If the server is
  killed or the network drops during a move, the camera keeps turning until the server
  reaches it again. Tested on the camera: a restarted server stopped it as soon as it
  connected, and after a power cut the camera stayed still and was reconnected.
- **A Stop without an answer is sent again** after 1.5 and 3 s, and a refused one at once. The answer to each of them
  counts for 7.5 s, so a slow camera is heard. After that each status read repeats it, until the camera
  accepts a move that was ordered after it. That Stop then answers `superseded`. A Stop ordered after the
  move, letting go, and the end of a hold without repeats never give way; a move that the camera refuses
  leaves the older Stop running.
- **A start can land late.** A move waits 0.9 s for the answer to its start, then gives up and sends Stop.
  The camera may still obey the start later, so its answer is waited for, and a Stop follows it at once. In
  case no answer comes, the position is read every second and further Stops go out after 1, 3, 7 and 15 s, or
  sooner when the count changes. If the camera could not be reached meanwhile, this lasts at least twice as long
  as that did. None of these Stops is sent while a newer move is under way. A start that never left
  the server, or that the camera answered with an error, needs no watch.
- **Not caught**, so the camera turns until the next Stop or connection: a start without an answer that lands after
  that watch, or after the camera was removed, reconnected (also by saving its settings) or the server was stopped,
  if that is more than about 6.5 s after closing began.
- **Stop answers** `COMPLETED` when the camera confirmed it, otherwise `timeout` after about 7.5 s. While an older
  start may still land, two equal position readings must show too that the camera rests; the watch goes on after that.
  It answers `superseded` when a newer move began before the camera confirmed the Stop.
- **A page repeats its Stop** until it is answered. All copies of one press have the same `press_id`, and each page
  names itself in the header `X-Minimappr-Page`. If another page or program moves the camera since the first copy
  arrived, a repeat answers `superseded` and the camera gets nothing. While the camera has not accepted a start
  for it yet, the repeat waits for up to 6 s; if it comes to nothing, the repeat stops the camera. The first copy always stops, and so does a Stop
  without a `press_id`. A press is remembered until 60 s after its last copy (256 at most).
- **At shutdown**, on a reconnect and when a camera is removed, everything that ends a camera's use has 8 s in total:
  its movement, Follow, the last Stops (6.5 s) and the logout. All cameras are closed at the same time. A camera known to
  rest is let go at once. One that cannot be reached all that time may go on turning; the next connection stops it.
- The probe script turns the camera through its full range with `--move`, so someone must be
  beside it. Without `--move` it only reads.

Measured through the server and its pages on the real camera (RLC-823S1, 2026-12-27):

| | Result |
|---|---|
| Letting go, or Stop | still after 0.3 to 0.9 s |
| Tab closed while holding | still after 0.9 s |
| Browser offline while holding | still after 1.1 s |
| 8 aims, also across pan zero | within about 0.7 degrees after 3.5 to 6.2 s |
| Stop during an aim | still after 0.6 to 1.0 s |
| Stop during Follow | still after 0.6 s, and it stayed so |
| A repeated Stop after a second person's newer move | answered `superseded`; that move went on |
| Network between server and camera cut for 9 s while holding | it kept turning and Stop answered `timeout`; still 0.3 s after the network was back |
| SIGTERM to the server while holding | still after 0.5 s; 1 login, 1 logout |
| Follow, target crossing at about 5 degrees/s | 19 to 40 degrees behind it |
| Tap on "up" | slow 7 to 10 counts, normal 22 to 30; "down" slow 10. Still 1.1 to 1.4 s after letting go |
| Holding "up" | slow 3 s: 46 counts, normal 2.5 s: 103, fast 1.2 s: 85, each with the time to get going |
| Letting go of a held "up" | still after 0.27 to 0.61 s |
| Stop during a held "up" | still after 0.31 s at slow, 0.41 s at normal, 0.50 s at fast |
| Held "up" until `near_the_top`, earlier limit | no flip. Slow 288 to 424, 343 to 421; normal 256 to 380, 256 to 391; fast 117 to 279, 126 to 310 |
| 13 taps on "up" at those limits | none moved the camera |
| Held "up" until `near_the_top`, present limit | no flip. Slow 325 to 419, normal 212 to 357, fast 118 to 241; then three taps at each: no movement |
| Upward speed while held | slow 18.3 to 18.7 counts/s, normal 48.8 to 49.6 |
| Aims upward | to 300 in 5.7 s (peak 306), to 400 in 10.8 s without overshoot |
| Aim above the top, twice | came to rest at 423, `target_above_safe_top`; the second gave no motor order |
| Click in the upper part of the picture | from 190 to 241 (peak 267), from 294 to 344 (peak 351) |
| Click on the top edge | from 254 to 356 (peak 362); from 331 to 422, `target_above_safe_top` |
| Follow above the top | came to rest at 421 and ended with `target_above_safe_top` |
| Tap on "up", then Stop at once | no movement, 4 of 4 |
| Position reads | median 318 ms, 29 % over 400 ms, longest 1.2 s |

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
- **Of two people, the camera obeys the one who asked last**, by the arrival of the requests. A hold,
  centre, aim, preset, camera action of an alert or calibration step (also one that is then refused) ends
  Follow and whatever an earlier request still does or waits for: that one is refused as `manual_move`,
  `calibration` or `replaced_by_follow`. It holds for rule cues that were heard before it, too. A late
  repeat of a hold that is over takes nothing, and repeats of a hold that has not started yet do not take
  the camera from each other. Whatever ends a hold ends its waiting repeats too. The return home after a cue counts as that cue.
- `move` and `center` follow arming, but not the rate limit or the no-go zones. Only the
  Reolink driver supports them.
- **Map points have no height.** The server uses the ground height under the camera: its
  position minus `capability_config.ptz_camera.height_above_ground_m`. Without either value
  the aim is refused (`camera_position_unknown`, `camera_height_unknown`).
- Changes to position, orientation, safety and `capability_config` reach a running camera
  at once and keep it armed. Only a `transport` that is different reconnects, and ends what the camera
  does as `camera_replaced`. Saving the same one again changes nothing, but it tries a camera that is not
  connected once more.

## Calibration (Reolink driver)

Until a camera is calibrated it refuses to aim at site positions (`not_calibrated`).
Set the camera's position first. Routes are under `/api/v1/nodes/{id}/effector/calibration`.

| Route | What it does |
|---|---|
| `POST /pointed-at` `{point: [east, north]}` | Quick: point the camera at something on the map, then send where it is. Sets the heading only, taking the mount as level. |
| `POST /survey` | Centers every AprilTag in the current picture, one after another, and records it. **Moves the camera.** |
| `POST /fit` `{tags: [{tag_id, position_m}], relative_to_camera}` | Fits the recorded tags to their measured positions and saves the result. |
| `POST /fit-tape` | Same, from what a tape and a compass give (below). |
| `POST /check` | Looks at a tag of the calibration and compares. **May move the camera.** |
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
- **Use true north.** Bearings and the site's north axis are true, not magnetic. Set the phone's
  compass to true north, or add the local declination (east positive) to each reading. A magnetic
  reading puts the declination, often 5 to 15 degrees, into every aim, and no error figure shows it.
- **Tape and compass** (`/fit-tape`), for a room without site axes. Give the lens height, each
  tag's straight distance from the lens, height and compass bearing, and some tag-to-tag
  distances. `core/effectors/tag_layout_fit.py` solves tag positions and mount together: the
  camera and the tape place the tags relative to each other, and the compass only sets north.
  Compass errors shared by all tags stay in every aim (`heading_sigma_deg` leaves them out).
  Measurements that do not fit are listed in `doubtful_measurements`.

  ```json
  {
    "lens_height_m": 0.33,
    "tags": [{"tag_id": 0, "distance_m": 1.4, "height_m": 0.76, "bearing_deg": 190}],
    "tag_distances": [{"tag_ids": [0, 3], "distance_m": 2.3}]
  }
  ```
- With too few or bunched tags the fit takes the mount as level and says so
  (`level_mount_reason`).
- **Bad measurements save nothing.** Above 3 degrees average error, or with a tape measurement more
  than 6 standard deviations off, the answer names the worst tag (`measurements_disagree:<tag>`).
  A level mount that would have to tilt more than 10 degrees gives `mount_tilt_implausible`. One
  tag fits every other mistake perfectly, so check it with `/check` on a second tag or by eye.
- **Measured on the RLC-823S1 (2026-12-25, tags 1.1 to 2.7 m away, tape and compass fit).**
  - Tags left out of the fit: 2.2 and 2.6 degrees off (tag 0, with the other three all more than
    30 degrees to one side) and 1.8 and 1.9 (tag 1). This includes the tape error, about 1 degree
    per 2.5 cm at 1.4 m. The two directions of approach differed by less than 0.5 degrees.
  - Tag 4, never seen by the fit of tags 0 to 3: 0.1 and 0.5 degrees off, in 3.8 and 4.8 s.
  - Tags used in the fit: 0.4 to 0.8 degrees off.
  - True north is known to about 3 degrees only, because it came from a compass.
- **The motor count can shift by itself.** On the RLC-823S1 it once did so by about 480 counts
  (108 degrees), probably during a turn some hours after a power cut. It could not be
  reproduced; over 15 further turns the count matched the picture within about a degree.
  - `core/effectors/motor_count_monitor.py` notices a change faster than the motor can turn,
    or one at rest. The move ends (`position_jumped`), aiming is refused
    (`calibration_outdated:motor_count`) and recorded tags are dropped.
  - Each reading is compared with the one before it and with the last one at rest: the count may only have gone
    the way the motor was told to turn, and no further than it can turn in the time between start and halt. One
    reading is taken at rest after every move.
  - At rest, a shift of more than 6 counts is found however slow the camera is. Right after a move the
    count may still change a little: 30 counts are found after an aim.
  - **During a fast turn a shift can stay unseen for good.** It then looks like a longer turn, also at rest. In
    simulations, 476 counts were found in aims with answers up to 0.3 s late; with answers 0.5 s or more
    late a shift toward the target was missed, and the aim "arrived" about 107 degrees off. A shift of 100
    counts was missed with answers 0.2 s late. In a slow hold (speed 6) 60 counts were missed with answers 1 s
    late or more, 200 were found. After a quick hold or with a slow camera, `/check` on a tag tells.
  - It cannot see a blocked head whose count runs on, or a shift while the server was not
    connected. **Run `/check` after a power cut or reconnect.** `checked_since_connect` says
    whether that happened. More than 4 degrees off fails the check (`calibration_shifted`).
  - A shift is saved with the calibration, so aiming stays refused after a reconnect or restart,
    until a check passes or the tags are recorded and fitted again.
- The result is stored in `capability_config.ptz_calibration`. Changing the camera's position,
  flip or mirror makes it outdated, and aiming is refused (`calibration_outdated:<what>`).
- Status then also reports `bearing_deg` (clockwise from north) and `elevation_deg`.
- The driver takes flip off to mean the camera hangs upside down. That case is tested only in
  calculation, not on a camera.

## Automatic aim (rules)

A rule can turn a camera to what was heard. No default rule does. Add one on the Rules page.
`PUT /api/v1/rules` replaces **all** rules: read them with `GET /api/v1/rules`, append this one,
and send the whole list back as `{"rules": [...]}`.

```json
{
  "id": "look_at_people",
  "scope": "detection",
  "when": {"label_categories": ["human"], "reporting_modalities": ["localized"], "min_confidence": 0.6},
  "actions": [
    {"type": "cue_and_capture", "destination": "effector", "payload": {"node_id": "cam-1"}}
  ],
  "cooldown_seconds": 30
}
```

Leave `"enabled": false` in it until the camera is calibrated and people know it can move.
**Disarming does not stop a rule** unless the camera's `require_arm_for_action` is on; it is off
by default.

Tested on the RLC-823S1 (2026-12-25) with made-up detections passed to the rule engine: the still showed the
target within 1 degree of the middle, about 9 to 11 s after it was heard (up to 3 s of that is
the rate limit). Bursts, old and unlocated detections, a hand taking over, the manual hold and
arming behaved as described below. Real audio has not been tested.

| Action type | What it does |
|---|---|
| `cue` | Aims. |
| `capture` | Saves a still from wherever the camera points. Needs no position. |
| `cue_and_capture` | Aims, waits for arrival and saves a still linked to the detection and track. No arrival, no still. |

**Not in a split deployment.** With `MINIMAPPR_PROCESS_ROLE` set to `api` and `ingest`, only the
api process connects to cameras, so manual control and Stop work there but rules cannot aim: the
alert says `not_found`. Automatic aim needs the default `combined` role.

**The pipeline only queues.** Each camera has one background worker
(`core/effectors/automatic_aim.py`), which exists only while there is work. It finishes the
move it is on, then takes the target heard last. Older ones that were waiting are `superseded`.
A target that waits for the rate limit can also be replaced. Aims go through the same
[interlocks](#safety-interlocks) and movement ownership as before.

**Which targets are used** (`core/effector_aim_target.py`):

| Skipped as | When |
|---|---|
| `placed_at_node` | The detection was heard but not located (`spatial_display_mode` is `node_only`), so its position is the node's own. |
| `bearing_only_camera_far` | Only a direction is known: `bearing_only`, or a range mode of `range_asymptotic`, `range_boundary` or `range_bearing_projected`. Used only when the camera is within `effector_aim_bearing_only_max_node_distance_m` (default `3.0`) of where the bearing starts. |
| `target_too_old` | Heard more than `effector_aim_max_target_age_seconds` ago (default `20`). Checked when the rule fires and again when the worker starts. |
| `target_time_in_future` | Dated that far ahead: the node's clock is wrong. |

- The map draws `range_bearing_projected` as localized, but its distance is assumed, so for
  aiming it counts as a bearing.
- With `entity_reporting_enabled`, a call that was not located can be placed at an earlier
  report of the same animal. The report's time then counts as its age.
- A node whose clock is wrong by less than the limit cannot be told apart from a fresh or
  slightly old detection.

**During a manual hold a cue is skipped (`held_by_manual`), not kept for later.** With
`entity_reporting_enabled`, a rule fires once per bird, so a bird first heard during a hold,
or skipped for any other reason above, is not looked at again while it stays the same bird. Keep `"reporting_modalities": ["localized"]` as in
the example: a call that was not located then does not use up the rule.

**The outcome is on the alert.** Its payload has `queued: true` at once, and later `status`,
`failure_class`, `detail` and `artifact_ids`. A failure, or a refusal someone has to fix
(`not_calibrated`, `interlock:disarmed`), makes the alert `action_failed`, which stays in the Open list. Ordinary skips
(`superseded`, `held_by_manual`, `held_by_follow`, and the table above except a wrong clock) do not. If someone
answered the alert in the meantime, their status stays. If the server is
killed during a move, the alert keeps `queued` without a `status`.

## Alert actions (a person asks from an alert)

`GET /api/v1/alerts/{id}/actions` lists what can be done with an alert, `POST` on the same address
does it. Code: `minimappr/core/alert_actions/`; each destination is one handler, listed in
`minimappr/api/alert_action_routes.py`. Tested with fake cameras and a fake broker only.

| `action` | What it does |
|---|---|
| `point_camera` | Aims once. |
| `point_camera_and_save_photo` | Aims, waits for arrival and saves one still. |
| `follow_with_camera` | Aims again and again at the alert's live track. See [Follow](#follow-a-camera-stays-on-one-live-track). |
| `send_to_home_assistant` | Publishes the event the bridge sends by itself for `cop` alerts. For a `cop` alert it is sent again. |

**It is a manual move.** It does not use the queue of automatic aim: old sounds are allowed, a
rule's cue does not replace it (`held_by_manual`), and the camera stays there. Arming, rate limit and
no-go zones apply as for `aim`.

**Stop counts from the moment the request arrives**, also while it waits for the database or the zone
check. A Stop (`stopped`), a disarm (`disarmed`), a new connection setting (`camera_replaced`) or a later
request of a person in that time refuses it, and nothing turns. The same holds for `aim`, `center`, `move`, `calibration/survey` and
`calibration/check`. In code: take `manager.movement_permit(node_id)` (or `movement_permits()` when the
camera is only known later) before the first `await`, and pass it on as `permit`. An alert action
handler does that in `state_at_arrival()`, takes the camera there (`take_meant_camera`: the named one, or the
only one), and gets the state back in `run`. A route that moves the camera for a
person calls `take_camera` there as well.

**Where it points** (`aimed_at.basis`):

| Basis | When |
|---|---|
| `live_track` | The alert's track is not dropped, is located and was heard in the last `effector_aim_max_target_age_seconds`, and the detection that placed it last says that the distance was measured (`range_refined`). Without that detection the track is not used. |
| `where_heard` | Otherwise: the snapshot stored with the alert, if it says that the distance was measured (`range_projection_mode` is `range_refined`). |
| `direction_heard` | The distance is assumed or not known, but the camera is within `effector_aim_bearing_only_max_node_distance_m` of a fixed microphone node that heard it. Only the direction is real: `position_m` is null, and `bearing_deg` (compass) from `heard_from_node_id` says where. |

**GET** answers `{alert_id, actions, history}`; an unknown alert is a 404. There is one entry per action
and camera:

```json
{
  "action": "point_camera", "destination": "camera", "label": "Point to where it was heard",
  "target_id": "cam-1", "target_name": "cam-1",
  "available": true, "failure_class": null, "reason": null,
  "aimed_at": {"basis": "where_heard", "label": "coyote", "track_id": null,
               "position_m": [10.0, 0.0, 2.0], "heard_from_node_id": null, "bearing_deg": null,
               "heard_ns": 1766700000000000000, "age_seconds": 600.0}
}
```

`reason` is `failure_class` in words, for people. `history` has the newest 20 rows of `alert_actions`
for this alert, with `reason` and `running`.

**POST** takes `{"action": ..., "target_id": ...}`. `target_id` is the camera; it can be left out when
there is only one. The answer comes when the camera has arrived, often after 4 to 8 s: 200 when `status`
is `COMPLETED`, 409 when it is `REJECTED` or `FAILED`, 422 for an unknown action or field. It has the
columns of the row below, `reason`, and `recorded` (false: it happened, but the outcome could not be
stored).

| `failure_class` | Meaning |
|---|---|
| `no_position`, `evidence_unreadable` | No snapshot (transcript and older alerts), or a broken one. |
| `placed_at_node` | Heard but not located. |
| `bearing_only_camera_far`, `bearing_origin_unknown` | Only a direction is known, and the camera is not beside the node, or the node moves or is gone. |
| `distance_not_recorded` | The snapshot does not say whether the distance was assumed (alerts from before this was stored). |
| `target_time_in_future` | A clock was wrong. |
| `no_camera`, `unknown_camera`, `camera_not_chosen`, `not_found`, `camera_position_unknown` | Which camera. `not_found`: the server is not connected to it. |
| `interlock:disarmed`, `interlock:no_go_zone`, `rate_limited`, `not_calibrated`, ... | As from the camera routes. GET leaves out `rate_limited`, which is over in seconds, and still reports a no-go zone during it. |
| `stopped`, `disarmed`, `camera_replaced` | Stop, disarm or a new connection setting, before the camera turned or while it did. |
| `manual_move`, `calibration`, `replaced_by_follow`, `superseded` | Somebody took the camera later than this was asked for. |
| `already_running` | The same request is still being carried out, or the camera follows for this alert already. After a Stop, or once somebody else took the camera, the same request counts as a new one. |
| `bridge_disabled`, `bridge_not_connected`, `bridge_events_off`, `bridge_purged`, `bridge_in_other_process`, `queue_full` | Home Assistant. |

`detail` for a photo says which half failed: `not_aimed`, or `aimed_without_still`.
`camera_moved_during_still` comes with a saved photo. For Home Assistant it is `handed_to_bridge`: the
bridge does not report whether the broker got it.

**The record is `alert_actions`, never the alert.** Columns: `id`, `alert_id`, `action`, `destination`,
`target_id`, `requested_ns`, `finished_ns`, `status`, `execution_id`, `failure_class`, `detail`,
`result_refs` (photo ids for `/api/v1/node-artifacts/{id}`), `aimed_at`. The row is written before
anything moves, with `status` `UNFINISHED`. If it stays so while `running` is false, the server ended
in between and nobody knows how it went. Rows are deleted after `retention_alert_actions_seconds`
(default 30 days), or with their alert.

**In the browser.** *Actions* on an alert card asks for the list when it is opened, not with each poll.
While a camera request runs, or nobody knows how it ended, a strip over every page names the camera and
has its *Stop*, whatever list or page is open. Stop is sent at once and repeated each second until it is
confirmed and the request has ended. After a Stop without an answer the
next one follows after 1.8 s, then every 4 s; the oldest is listened to for 8 s, because the server says after
7.5 s at the latest whether the camera has stopped, and at most two are open. Meanwhile the strip says "Stop not confirmed" and why; one that the server already has still counts. A held move button
ends the repeats only when the server has accepted the move. It waits up to 2 s for the answer to an open
Stop; after that the press is refused, so that the camera does not start by surprise.
If the server answers `superseded`, someone's newer move began after this Stop: it is not repeated, and the
strip says so for 5 s; a new press is a new Stop.
Until then no other action can be started for
that camera. An action that still runs cannot be started again from its alert. Stop in the camera panel works the same way. The result of a request stays on the card
until the page is reloaded; after that it is in the list under "Asked before". No answer from the server, or an `UNFINISHED` row that is not `running`, reads "Outcome unknown". After
a lost answer the page asks for the history every 3 s until the row of the request, or for Follow the camera's
`follow` status, says how it went, or a Stop is confirmed. The row is the only new one with that action and
camera; clocks are not compared. With several new ones the card stays "unknown", and the strip lets go when
none of them runs.

A handler answers when the action is over, or gives an `OngoingAction`: its row stays `UNFINISHED` with
`running` true until its `ending` returns. At shutdown the cameras are let go first, then these rows are
completed.

An aim at a map point or a track, and a click into the picture that centers a point, are in the strip by the
same rules: from the request to its answer, and as "Outcome unknown" when no answer came. A refusal is shown
where it was asked for; when that menu, row or page is gone, the strip says "Not done" and why for 10 s.

A `REJECTED` answer ends the line. A `FAILED` one keeps it as "Outcome unknown", also for an alert's action,
unless its `failure_class` shows that the camera rests (`FAILURES_WITH_CAMERA_AT_REST` in
`minimappr-frontend/src/api/ptz.rs`): a fault such as `timeout` can come from the final Stop itself.
A new code of the server has to be put into one of the two lists there
(`tests/test_camera_failure_codes_known_to_page.py`). A Stop that is answered with `not_found` is not repeated:
the strip says that the camera is no longer there.

**Split deployment.** The api process has the cameras, so camera actions work there. The ingest process
does not serve these addresses. Home Assistant's connection is in the ingest process, so sending is
refused with `bridge_in_other_process`.

## Follow (a camera stays on one live track)

Code: `minimappr/core/effectors/follow_*.py` (the session) and `minimappr/core/alert_actions/follow_handler.py`.
Tested with `tests/fake_reolink_camera.py`; what was tried on the real camera is in the table further up.

`POST /api/v1/alerts/{id}/actions` with `{"action": "follow_with_camera"}` answers when the camera has
arrived for the first time: **202** with `status` `UNFINISHED` and `running` true. A refusal before that is
409, as for the other actions. It needs a live, located track with a measured distance (`live_track`
above); a stored position is not enough.

| Setting (`MINIMAPPR_...`) | Default | Meaning |
|---|---|---|
| `effector_follow_reaim_interval_seconds` | `4` | From one aim to the next. The camera's rate limit counts too. |
| `effector_follow_time_limit_seconds` | `300` | Then it ends. |
| `effector_follow_minimum_turn_degrees` | `2` | Smaller turns are not made: the motor is heard by the microphones. |

**It ends once and never starts again**: not after the manual hold, not after arming, not after a restart.
The first reason counts. It is in `detail` of the row when Follow had aimed at least once (`status`
`COMPLETED`), otherwise in `failure_class` (`REJECTED`); `reason` has it in words.

| Reason | When |
|---|---|
| `stopped` | Stop, from anywhere. |
| `manual_move` | A hold, centre, aim, preset or *Point camera*, also when that move is then refused. |
| `calibration` | Tag, survey, fit, check or clear. A fit or *It points here* while the camera turns is refused as `camera_not_at_rest` and changes nothing. |
| `disarmed`, `camera_reconnected`, `camera_replaced`, `camera_removed` | What it says; `camera_replaced` is a new `transport`. |
| `track_lost` | Dropped, gone, or not heard for `effector_aim_max_target_age_seconds`. |
| `track_heard_only`, `track_direction_only` | Still heard, but without a measured place. |
| `track_not_measured` | Still heard, but no update said for `effector_aim_max_target_age_seconds` that its distance was measured. |
| `replaced_by_follow` | A Follow of another alert on this camera, also when it is then refused. The same Follow asked for again answers `already_running` and changes nothing. |
| `follow_time_limit`, `server_shutdown` | |

- **A refusal at a later aim is final** (no-go zone, rate limit, camera error): the row gets that `status`
  and `failure_class`, with `detail` `followed_until_refused`. Nothing is tried again.
- **A manual aim ends Follow even if that aim is then refused**: the person wants the camera for something else.
- An update that does not say how its distance was found is not aimed at. The camera waits for the next
  one until the last measured place is too old (20 s by default), then Follow ends as `track_not_measured`.
- **It follows one track id.** Another track of the same species never takes over.
- Rule cues for this camera are skipped as `held_by_follow`. Other cameras are not affected.
- After a crash the row stays `UNFINISHED` with `running` false, and nothing moves.
- `GET /api/v1/nodes/{id}/effector/status` has `follow`: the latest session, with `active`, `track_id`,
  `label`, `alert_id`, `started_ns`, `until_ns`, `ended_ns`, `ended_reason` and `ended_reason_text`. The live
  status broadcasts have it too. It is forgotten at a restart; the row is not.

**In the browser** the server's `follow` status alone puts a line with *Stop* into the strip over every page,
whoever asked for it. On the page that asked, the line is there from the press, before the first aim. The
browser never aims again by itself; while Follow runs it only reads the alert's history every 3 s. The alert's
card and list say "Ended" with the reason, never "Done", and the camera panel shows the followed track, *Stop*, and
why the last Follow ended. If the node list cannot be loaded any more, the strip says that the camera may still
turn. If it was never loaded, the strip says that the state of the cameras is not known, with *Try again* and a
*Stop* for each camera this browser knows by name: from an earlier visit or from an alert's actions. "Stop
confirmed" stays there for 5 s, because no movement ends to show that it worked.

In code, `MovementState.follow` is the only session that may aim. `end_follow(reason)` takes it away before
anything is awaited, and every aim is compared with it after each wait and again before the first motor
command. Whatever newly moves a camera must go through `PtzMovementControl`, and call `take_camera` on arrival
if a person asked for it.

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
- **Arrival.** `AbsoluteMove` and `RelativeMove` answer before the camera has arrived. For
  `cue_and_capture` the driver then asks for the position until it is within 1.5 degrees of
  the target, for at most 15 s. A camera that reports no position gives
  `arrival_unconfirmed` and no still. Tested only against mocks.
- **Dwell, then return home.** After an automatic aim (not a manual one), the camera holds for
  `effector_slew_dwell_seconds` (default `10.0`; `0` disables the return). It then calls
  `GotoHomePosition`, or slews to the home bearing (pan 0, tilt 0) if the camera has no home
  preset. A newer slew cancels a pending return.

The `effector_*` settings can only be set through environment variables
(`MINIMAPPR_EFFECTOR_SLEW_DWELL_SECONDS`, and so on). They are not in the PATCH allowlist,
so `data/config.yml` ignores them.

## Safety interlocks

`EffectorManager._check_interlocks` (`minimappr/core/effectors/registry.py`) runs before
every aim at a site position (rules, `aim`, alert actions, each aim of Follow). `move`, `center` and calibration follow arming
only, and `stop` skips every check. It checks the node's `safety` block, which you edit with
`PATCH /api/v1/nodes/{node_id}/safety`:

| Check | Rejection | Config |
|-------|-----------|--------|
| Armed | `interlock:disarmed` | `require_arm_for_action` (default `false`); arm with `POST .../effector/arm` |
| Rate limit | `rate_limited` | `min_action_interval_seconds`; falls back to `effector_min_slew_interval_seconds` (default `3.0`) |
| No-go zones | `interlock:no_go_zone` | `no_go_zone_ids`: the slew is refused if the target point falls inside any listed zone |

A rejection returns a `REJECTED` execution result with the reason as `failure_class`, and is
logged at INFO. Only [alert actions](#alert-actions-a-person-asks-from-an-alert) keep a record of it.
