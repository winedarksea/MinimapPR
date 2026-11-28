# Field app usable — T1 bench tooling (Python/shell)

Branch `field-app-usable-t1`. Host + N joiners for the session scripts, a local relay launcher, a relay session e2e and a screenshot helper. No adb was run in this phase.

## What landed

| File | What |
|---|---|
| `scripts/chirp_lab/devices.json` | New top-level `"session_joiners": ["sm_a037f", "pixel3a"]` (the triangle bench joiners). Serials, `session_roles` and `roles` unchanged. |
| `scripts/field_app/session_device_roles.py` (new) | Role resolution: `host`, then `join`, `join2`, `join3`… (the first joiner keeps the historic name). `--joiner-device` is repeatable; `--all-joiners` uses `session_joiners`; with neither, `session_roles.join` as before. Unknown or duplicated phones fail loudly. Under `--wifi`, a device whose `serial` is already `ip:port` (the 3a) keeps that serial; `--device-serial NAME=SERIAL` overrides a serial for one run (the 3a's changing port). |
| `scripts/field_app/session_launch_extras.py` (new) | Builds `mode session` extras. Historic keys unchanged. New keys are sent only when set: `transport` (`lan`/`relay`), `relay_url`, `join_code`, `models` (comma list). |
| `scripts/field_app/session_entry_status.py` (new) | Parses `SESSION_ENTRY {json}`. Keys are looked up in snake_case or camelCase. Fails with `SessionEntryLineMissing` when the line is absent. `wrong_join_code_with_same_lookup()` keeps the lookup half and changes every secret digit, so the relay still resolves the code and the host has a failed exchange to count. |
| `scripts/field_app/session_health_checks.py` (new) | Pure checks: joined, sealed (`transport_unsealed` must be exactly `false`), live ranges (1 joiner: the historic host peer range; N joiners: every pair in `ranged_pairs` against one tape distance), N nodes in every picture, a picture from every phone, stale diagnostics. |
| `scripts/field_app/relay_session_e2e.py` (new) | Relay bench 4.3 (steps below). |
| `scripts/field_app/run_local_relay.sh` (new) | `wrangler d1 migrations apply --local` then `wrangler dev --local --ip 0.0.0.0 --port 8787 --var SESSION_MAXIMUM_INBOUND_MESSAGES:1000000`. Detects the LAN IP with `ipconfig getifaddr en0` (`--interface`, `RELAY_LAN_IP` override) and prints the `relay_url`. Runs `npm install` on first use. |
| `scripts/field_app/phone_screenshots.py` (new) | `adb exec-out screencap -p` for every session phone into `data/field_app/screenshots/<ts>_<label>/<role>_<device>_<theme>[_<screen>].png`. Light/dark via `cmd uimode night yes|no`; the original mode is restored afterwards. `--themes current` leaves the theme alone. |
| `scripts/chirp_lab/two_phone_session_e2e.py` | Supports N joiners. All joiners launch after the host. The join gate waits for every joiner. `polls.jsonl` keeps `"joiner"` (first joiner) and adds `"joiners": {role: status}`. N > 1 checks every triangle side. New `--models`. The two-phone CLI is unchanged. |
| `scripts/field_app/session_picture_pulls.py` | Pull records gain `"session_entry"`. `load_lab_config_with_roles` delegates to `session_device_roles` and accepts a str or a list. |
| `scripts/field_app/session_picture_parsing.py` | `SESSION_ENTRY_PREFIX`. The dumpsys pattern also matches `SESSION_ENTRY` (additive). |
| `scripts/field_app/score_session.py` | Repeatable `--joiner-device`, `--all-joiners` and `--device-serial`. `--phone-xy ROLE=east,north` (repeatable) scores bearings of every pair for N phones. `--phone-a-xy/--phone-b-xy` still work. Geometry key `positions_by_role`. |
| `tests/test_field_app_multi_phone_session.py` (new) | 17 tests: roles, serial rules, extras, SESSION_ENTRY, wrong code, health checks, three-phone scoring, screenshot helpers. |

## SESSION_ENTRY contract the scripts expect (for phase I1)

One line per dumpsys of the service, on the host at least (joiners may print it too):

```
SESSION_ENTRY {"transport":"relay","state":"hosting_cellular","join_code":"ABCD-123456",
               "join_code_expires_at_unix_ms":1795790867000,"member_count":3,
               "failed_attempts":1,"maximum_failed_attempts":5,"relay_connected":true,"failure_reason":null}
```

- `transport`: `SessionTransportKind.wireName` (`lan` | `relay`).
- `state`: snake_case `SessionEntryState` (`idle`, `preparing`, `hosting_wifi`, `hosting_cellular`, `joined`, `failed`). CamelCase is also accepted.
- `member_count`: the host's view, host included. The relay e2e requires it to equal N+1.
- `failed_attempts` must increase when a wrong code is typed. The e2e uses this to detect wrong-code attempts.
- Sealing is read from the existing `SYNC_STATUS.transport_unsealed`, which must be `false` on every phone on the relay.
- The line has to appear before the session controller exists. Today `SessionServiceRun.dumpLines()` returns nothing until then, but the host's join code is needed before any joiner starts.

## Relay e2e steps (`relay_session_e2e.py`)
1. Mac-side `GET <relay_url>/v1/health`. Fails fast if the relay is down.
2. Host launches with `transport relay`, `relay_url`. It waits for `join_code` in the host's SESSION_ENTRY. A missing line is a hard failure.
3. Wrong-code check: the first joiner types the code with every secret digit changed. The host's `failed_attempts` must rise and that joiner must not join. That joiner is then sent `SESSION_STOP` and relaunched with the real code.
4. All joiners launch with `join_code`. Waits until everyone is joined and the host's `member_count` is N+1. Polls for `--duration-s`. Checks sealed, minimum rounds, optional `--tape-distance-m`, N+1 nodes in every SESSION_PICTURE after `--picture-grace-s`, and a picture from every phone.
5. `--relay-restart-check`: waits for Enter while you restart `run_local_relay.sh`, then requires a rejoin with rounds advancing. Pictures during the restart window are excluded from the node-count check.
6. `--screenshots [light,dark|current]` captures every phone once all have joined.

"No cloud session appears in any Join list" stays a by-hand check.

## Deviations
- The relay state persists under `field-relay-worker/.wrangler/relay-bench`, not the plan's `.relay-bench`. `.wrangler/` is already gitignored and `.relay-bench` is not. I do not own `field-relay-worker/.gitignore`.
- The defaults for `session_roles` were not changed: the two-phone default joiner is still `pixel10proxl`. The triangle bench uses `--all-joiners`.
- N-phone ranges use one tape distance for every side, which fits the equilateral 50 cm bench. Per-side tapes are not supported.

## Tests
- `tests/test_field_app_*.py`: 53 passed (17 new).
- Full suite (`tests/ --ignore=tests/test_soak_harness.py`): 2733 passed, 85 skipped, 3 xfailed (18 min). A first attempt stalled at 0% CPU in `test_ambisonics_cross_language_parity`, probably waiting on a cargo lock held by another agent's build; the rerun went through.
- CLI `--help` smoke for all four Python entry points. The relay e2e against a closed port fails cleanly at the health check. `bash -n` on `run_local_relay.sh`. wrangler itself was not started in this phase.

## Needed from other phases / integration
- **I1**: emit `SESSION_ENTRY` per the contract above, including before the controller exists. Parse the extras `transport`, `relay_url`, `join_code`, `models`, absent meaning today's behaviour. Keep `SYNC_STATUS.transport_unsealed` accurate on the relay.
- `wrangler dev` runs `worker-build --release` (the `[build]` command); `worker-build` and the `wasm32-unknown-unknown` target are already installed on this laptop.
- The 3a's Wi-Fi adb port changes. Pass `--device-serial pixel3a=<ip:port>` or update `devices.json`.
