# Faint-call admission: both ingest backends, two candidates

Review item F (faint-call admission). It began as a measurement with every default unchanged. Since 2026-12-24 the relative trigger, the median-channel level and the same-sound check are on by default in both ingest backends (see "Same-sound check" below). The short-block and clearest-channel settings are still off.

## Recommendation

| setting | today | recommended | why |
|---|---|---|---|
| `trigger_noise_floor_relative_enabled` (direct ingest) | **on** since 2026-12-24 | **on** | Quiet site: admission goes from 0% to 69% of calls with no false triggers. In rain it costs the same 77/h steady false triggers that the sidecar already runs with by default. This also gives both backends the same semantics. **Wave 4: held off.** A 1 h offline replay gives steady rain false triggers of 20/h with it off and 73/h with it on, plus 6 in the first 30 s. The 161/h app figure is 2 triggers in 45 s of exposure. **Now on**, together with the median-channel level and the same-sound check, which removes those rain triggers. |
| `trigger_noise_floor_median_channel_level_enabled` (direct ingest, C9) | **on** since 2026-12-24 | **on together with the relative trigger** | The relative trigger follows the median channel's frame RMS instead of the strongest channel's. Rain false triggers fall to the absolute gate's own rate, and quiet admission is unchanged. With the relative trigger off it still changes one thing: when `localization_impulse_family_enabled` is on, the impulse family's short-block test is judged against the median-channel floor (see C9 below). Read at startup (restart required). The sidecar has its own key, `localization_trigger_median_channel_level_enabled`, also on. If the median channel is dead (one of 2 microphones, two of 4), the median is taken over the live ones, so the node still hears faint calls. See "C9: rain-robust relative trigger" below. |
| `trigger_cross_channel_similarity_enabled` / `localization_trigger_cross_channel_similarity_enabled` | **on** since 2026-12-24 | **on** | A trigger opens only when the microphones hear the same sound. It removes the noise triggers of nodes with 3 or more microphones. Without echo it lost none of 8,724 simulated calls on healthy nodes. Nodes with 1 or 2 microphones are not checked. See "Same-sound check" below. |
| `trigger_short_block_excess_enabled` / `localization_trigger_short_block_excess_enabled` | off | **on, after a warm-up fix** | Sidecar, quiet site: admitted rises from 50% to 73% and solved from 46% to 65%. Chips admitted go from 1/8 to 6/8, and straddling chips from 0/4 to 3/4. Steady false triggers rise only 77 to 83/h in rain. The catch is startup: the block fluctuation term starts at 0 dB and converges on a 20 s time constant, so rain produces a burst (19 vs 6 false triggers in the first 30 s). Seed or warm up `mean_short_block_excess_db` before turning it on. |
| `omni_scan_clearest_channel_gate_enabled` | off | **off** | No call was classified in either mode at any scan phase. The binding limit is the absolute `omni_scan_min_rms = 0.001` over a 21 s window, not the channel mean. The clearest channel is only about 3 dB above the mean. A gate relative to the floor is the follow-up worth measuring. |
| `omni_scan_noise_floor_relative_enabled` | off | **on (done, wave 4)** | Calls classified go from 0/26 to 15-20/26 per scan phase on both quiet and rain, which is every call a 21 s scan window fully contains. Scans passing with no call: 0. Over 30 min of rain-only noise, 22 scans/h pass, and the real omni chain labels every one `unknown` at confidence 0, so it costs classifier CPU but adds no false detections. Until wave 4 the sweep replay never passed this gate's config to the scanner, so its 0/26 measured only the absolute gate. |

Compute cost of the short-block candidate is about 1.5x the trigger decision. Python: 22 to 34 µs per 4 x 960 frame. Rust: 4.0 to 8.5 µs (`cargo test --release -p minimappr-core short_block_cost -- --ignored --nocapture`, measured at load average ~20). Either way it is negligible beside the sidecar's 350-500 CPU s per 2-minute run.

## C9: rain-robust relative trigger (2026-12-12)

**Why rain triggers.** Rain is a steady floor plus about 150 independent drop clicks/s on each microphone. The strongest channel's 20 ms frame RMS therefore has a heavy upper tail. Over 1 h of rain, its 99.99th percentile sits 12.4 dB above its 30th percentile. The bar is `snr_db` (8 dB) plus 1.5 x the mean excess, and a mean underestimates that tail. The median channel's tail is only 7.2 dB at the same percentile. On the quiet background, every level statistic tested spreads less than 0.6 dB.

**What was tried.** Offline proxy: the Python trigger decision (absolute OR relative, 0.8 s cooldown) per frame on the sweep capture, scoring admission the way `score_call` does, plus a 1 h replay of rain noise. This proxy reproduces the full-app numbers for `current` and `off`.

| variant (relative trigger on unless noted) | quiet admission | rain admission | rain false/h (1 h, steady) | rain startup false (first 30 s) |
|---|---|---|---|---|
| off (absolute gate only, today's default) | 0% | 46% | 20.2 | 0 |
| current (strongest channel, one-pole 20 s rise / 0.5 s fall) | 69% | 65% | 72.6 | 6 |
| current + frame allowance seeded during warm-up | 69% | 58% | 71.6 | 1 |
| fall 2 s (slower release) | 69% | 58% | 90.8 | 5 |
| fall 5 s | 69% | 58% | 101.8 | 3 |
| p30 of the last 10 s as floor | 69% | 58% | 102.9 | 3 |
| p50 of the last 10 s as floor | 69% | 58% | 89.7 | 1 |
| 1 ms block median per channel, median over channels | 62% | 88% | 20.2 | 0 |
| top-quartile 1 ms blocks trimmed, median over channels | 58% | 88% | 20.2 | 0 |
| top-quartile 1 ms blocks trimmed, strongest channel | 58% | 88% | 30.3 | 2 |
| second-strongest channel | 69% | 77% | 21.2 | 1 |
| weakest channel | 69% | 96% | 21.2 | 1 |
| median channel, mean of the two middle mean squares (as first built and swept) | 69% | 85% | 20.2 | 1 |
| median channel, mean of the middle two, allowance seeded | 69% | 77% | 20.2 | 0 |
| median channel, mean of the middle two, `snr_db` 6 | 88% | 100% | 31.3 | 6 |
| **median channel, lower middle (2nd weakest of 4; shipped)** | **69%** | **92%** | **20.2** | **0** |
| median channel, lower middle, allowance seeded | 69% | 85% | 20.2 | 0 |

Changing only the floor tracker (slower release, percentile floors) makes rain worse. A higher floor shrinks the mean excess, so the bar drops while the tail stays. The fix that works is the level statistic, not the floor. A real source reaches every microphone of a node, while a click usually reaches one, so the median channel keeps calls and drops clicks. The weakest channel admits more in rain but would discard a call that one blocked or dead microphone misses. Block-median and trimmed levels lose chips at the quiet site. For an even channel count the shipped level takes the lower middle channel, not the mean of the two middle ones. On a 2-channel node that mean would let a +20 dB click on one mic lift the level by 17 dB. On three more rain seeds (1 h each), the lower-middle level adds 1/h over the absolute gate (24.2 vs 23.2, 20.2 vs 19.2, 17.1 vs 16.1), with 0-2 startup false triggers. The strongest channel adds 30-42/h.

Impulse family: `fusion_node` builds the relative trigger whenever `localization_impulse_family_enabled` is on, even with the relative trigger off, so this key also moves the floor that the family's short-block test is judged against. That is accepted rather than designed. Over a 20 min rain replay with the family on, median-channel level on cuts impulse false triggers from 1 to 0, and the total steady rate goes from 30.8/h to 27.7/h with the relative trigger off and from 80.0/h to 27.7/h with it on. Impulse-family chip recall under the median-channel floor was not re-measured. Re-run the impulse gate before turning both on.

**Full-app sweep** (`MINIMAPPR_ENABLE_FAINT_ADMISSION_SWEEP=1`, new candidate `direct_relative_median_channel`; 38 min 55 s at load 15-55 from other worktrees). It ran on the first build, which averaged the two middle channels. The shipped lower-middle level was scored with the offline proxy only (table above), where it is equal or better on every column:

| candidate | background | admitted | solved | classified | stored localized | false trig/h (app) | offline steady false/h (20 min) | offline startup false |
|---|---|---|---|---|---|---|---|---|
| direct_default | quiet | 0% | 0% | 0% | 0% | 0 | 0 | 0 |
| direct_relative | quiet | 69% | 65% | 69% | 69% | 0 | 0 | 0 |
| direct_relative_median_channel | quiet | 69% | 65% | 69% | 69% | 0 | 0 | 0 |
| direct_default | rain | 46% | 46% | 46% | 46% | 81 (1 in 45 s) | 28 | 0 |
| direct_relative | rain | 65% | 62% | 65% | 65% | 161 (2 in 45 s) | 77 | 6 |
| direct_relative_median_channel | rain | **85%** | **81%** | 85% | 85% | 81 (1 in 45 s) | **28** | 1 |

(Solved for direct ingest is 62-65% in this run, against 4-12% in the 2026-11-26 run below, because solver fixes landed in between. The sidecar rows of this run are in the sweep's own markdown output.)

**Decision (2026-12-12): both keys stayed off** because `tests/test_onset_attribution_scenarios.py::test_single_tetra_overlap_labels_both_birds` fails with the relative trigger on, with or without the median channel (recall 0.5, label accuracy 0.75: the first robin call is lost). Admission and rain both passed the bar.

**Decision (2026-12-24): both keys are on**, with the same-sound check. The overlap test runs once per trigger: it passes with the absolute trigger and is a strict expected failure with the relative trigger.

**Why the overlap test fails.** An earlier version of this page blamed the reporting window. That was wrong. `detect_onsets` (`minimappr/core/onset_detection.py`) depends on where its window starts. The relative trigger fires on the robin's first 43 ms frame, one frame before the absolute gate, so the window starts earlier and is mostly silent. The spread of the onset strength is then zero or tiny. When it is zero, a fallback lets only the strongest onset pass. When it is tiny, every flicker passes and the limit of four onset clusters drops a bird. The absolute trigger has the same weakness: shifting its window by up to 60 ms breaks 5 of 9 positions. The fix belongs in onset detection, not in the trigger.

**Sidecar.** The sidecar's relative trigger used the strongest channel's RMS and ran at 77/h in rain. It now takes the same median-channel level as direct ingest, under its own key `localization_trigger_median_channel_level_enabled`.

## Same-sound check (2026-12-24)

A frame that is loud enough to trigger must also be the same sound on the node's microphones. Self-noise and rain clicks are independent per microphone, a real sound reaches all of them. The check is in `minimappr/core/cross_channel_similarity.py` with its twin in `minimappr-core/src/stage1/cross_channel_similarity.rs`, and it applies to the absolute and the relative trigger.

**Score.** The peak normalized cross-correlation of each microphone pair, over the lags the pair's spacing allows, in three bands. Any band may pass. With 4 or more live microphones three must agree, with 2 or 3 live ones two must agree. Each frame gets one judgement, on 80 ms of audio (plus the crossing time on arrays wider than about 60 cm). A longer upload is judged at its loudest part.

**Wide arrays.** On an array wider than about 60 cm the last microphones may hear a call only after the loud frame has ended. The frame then waits for the time a sound needs to cross the array. Later audio does not count for it, and a packet gap or clock step drops it. The trigger keeps the time of the loud frame. The solve window is longer by the crossing time, so it holds the call on every microphone. Smaller arrays keep their window.

| band | two agree | three of four | three of five to eight |
|---|---|---|---|
| low, 100-500 Hz | .90 / .95 / .97 | .62 / .77 / .90 | .80 / .85 / .90 |
| high, 1-8 kHz | .48 / .56 / .62 | .28 / .32 / .43 | .33 / .38 / .45 |
| wide, 100 Hz-16 kHz | .36 / .40 / .48 | .20 / .23 / .28 | .25 / .28 / .32 |

The three values per cell are for arrays whose longest pair lag is up to 0.5 ms, 4 ms and 20 ms (about 15 cm, 1.2 m and 6 m). They are the highest score of 4 h of rain plus a margin. The thinnest margin is 1.08x, in the low band. The high and wide bands have at least 1.26x.

**Which nodes.** Nodes with 1 or 2 microphones are not checked: on 2 microphones, echo 6 dB stronger than the direct sound hid about 5.5 % of calls. A microphone is dead when its RMS is at or under 1e-5 (digital silence). A node with 3 or more microphones and only one live does not trigger, because one channel alone is no agreement and looks just like a fault. The funnel counts it as `fewer_than_two_live_microphones`, apart from `different_sounds`.

**Noise triggers.** 4 h per cell, 4 microphones unless noted.

Per hour, before (each backend's old default) and after. After is 0 in every cell.

| backend | node | upload | white, before | rain, before | quiet, before | after, all three |
|---|---|---|---|---|---|---|
| direct ingest | 4 microphones | 20 ms | 4,343 | 14 | 0 | **0** |
| sidecar | 4 microphones | 20 ms | 4,490 | 74 | 0 | **0** |
| sidecar | 4 microphones | 80 ms | 4,470 | 0.8 | 0 | **0** |
| sidecar | 4 microphones | 112 ms | 3,985 | 0.3 | 0 | **0** |
| sidecar | 4 microphones | 320 ms | 3,665 | 0.3 | 0 | **0** |
| sidecar | 4 microphones | 1 s | 3,371 | 0 | 0 | **0** |
| sidecar | 4 microphones, one dead | 20 ms | 4,474 | 91 | 0 | **0** |
| sidecar | 4 microphones, two dead | 20 ms | 4,430 | 138 | 0 | **0** |

Direct ingest also gave 0 after the change at 112 ms, 320 ms and 1 s, with one and two dead microphones (rain and white), with 3 microphones 6 m apart, and with 8 microphones 1.2 m apart (rain only). The highest score in any of these runs was 0.85 of its threshold.

**Calls lost by the check.** Simulated calls of 8 to 30 dB in-band SNR that the level test admits.

| node | echo | background | calls | lost |
|---|---|---|---|---|
| healthy, 3 to 8 microphones, 5 cm to 6 m | none | quiet and rain | 8,724 | 0 |
| one dead microphone | none | quiet | 2,858 | 0 |
| one dead microphone | none | rain | 15,142 | 3 (0.02 %) |
| two dead microphones of four | none | quiet | 1,727 | 0 |
| two dead microphones of four | none | rain | 2,215 | 1 (0.05 %) |
| 4 microphones, 5 cm, 1 m and 6 m | as strong as the direct sound | quiet and rain | 4,304 | 0 |
| 3 microphones, 5 cm; 8 microphones, 15 cm | as strong | quiet and rain | 2,971 | 0 |
| 3 microphones, 6 m | as strong | quiet and rain | 1,375 | 7 (0.5 %) |
| 4 microphones, 5 cm | 6 dB stronger | quiet and rain | 1,823 | 1 (0.1 %) |
| 3 microphones, 5 cm | 6 dB stronger | quiet and rain | 1,814 | 7 (0.4 %) |

An earlier run with other seeds lost 0 of 15,432 calls without echo, dead microphones included, and 8 of 1,811 (4 microphones) and 7 of 1,788 (3 microphones) in the strongest echo. The four losses with dead microphones are faint calls (8 to 16 dB) during rain. In the ones looked at in detail, drops on two microphones at once made the frame loud, not the call. In uploads of 112 ms and 320 ms, 4,871 calls without echo lost none, and 5,044 with echo as strong as the direct sound lost 5 (0.1 %).

**Nodes with 2 microphones.** Not checked, so noise still triggers them.

4 h each, 5 cm apart, real default classifiers, direct ingest. "Visible" is a detection the user would see.

| noise | triggers per hour | visible detections in 4 h |
|---|---|---|
| quiet | 0 | 0 |
| rain | 99 | 0 |
| white | 4,183 | 0 |
| steady pink | 4,500 | 2 (red-breasted nuthatch 0.40, northern saw-whet owl 0.41) |

The absolute trigger alone caused the white and pink triggers, both visible detections, and 9 of the 99 per hour in rain. The noise texture filter marks both detections as noise but does not hide them, by decision. The sidecar replay gives 44 triggers per hour in rain with 20 ms uploads and 0.3 with 80 ms ones.

**Full-app sweep** (same calls as "Results" below, `MINIMAPPR_ENABLE_FAINT_ADMISSION_SWEEP=1`, 2026-12-24). Repeated on the final code on 2026-12-25 (35 min 25 s at load 0.4-1.9): admission and false triggers are the same in every row, and solved and classified differ by at most one call (4 %).

| candidate | background | admitted | solved | classified | stored localized | false trig/h (offline, 20 min steady) | offline startup false |
|---|---|---|---|---|---|---|---|
| direct_absolute (old default) | quiet | 0% | 0% | 0% | 0% | 0 | 0 |
| direct_relative_median_channel | quiet | 69% | 65% | 69% | 69% | 0 | 0 |
| **direct_same_sound (default)** | quiet | **69%** | **65%** | 69% | 69% | 0 | 0 |
| sidecar_relative (old default) | quiet | 50% | 50% | 58% | 58% | 0 | 0 |
| **sidecar_same_sound (default)** | quiet | **50%** | **50%** | 58% | 58% | 0 | 0 |
| direct_absolute (old default) | rain | 46% | 46% | 46% | 46% | 28 | 0 |
| direct_relative_median_channel | rain | 92% | 88% | 92% | 92% | 28 | 0 |
| **direct_same_sound (default)** | rain | **92%** | **85%** | 92% | 92% | **0** | 0 |
| sidecar_relative (old default) | rain | 46% | 46% | 58% | 58% | 77 | 6 |
| **sidecar_same_sound (default)** | rain | **54%** | **54%** | 62% | 62% | **0** | 0 |

**Limits.**

- Strong echo loses calls (table above). That was accepted for nodes with 3 or more microphones.
- A broken microphone that still makes noise above 1e-5 counts as live. With two of those on a 4-microphone node, the median level follows a broken one, so faint calls can be missed.
- A sound that really is shared, such as wind shaking the whole node or a hum in the supply, passes the check.

## Results

Run: `MINIMAPPR_ENABLE_FAINT_ADMISSION_SWEEP=1 pytest tests/test_faint_call_admission_sweep.py::test_faint_call_admission_sweep`. It took 17 min 47 s wall on 2026-11-26, with 1-minute load average 2.4-10.6 from unrelated processes, recorded per cell. Each cell has 26 calls: steps of 16, 20, 24 and 28 dB in-band SNR per kind and alignment, plus two startup syllables.

| candidate | background | admitted | solved | classified | stored localized | false trig/h (app, 45 s exposure) | false trig/h (offline, 20 min steady) | offline startup false trig (first 30 s) | trigger µs/frame (Python) | sidecar CPU s |
|---|---|---|---|---|---|---|---|---|---|---|
| sidecar_default | quiet | 50% | 46% | 54% | 54% | 0 | 0 | 0 | 23 | 478 |
| sidecar_short_block | quiet | **73%** | **65%** | 62% | 62% | 0 | 0 | 0 | 34 | 515 |
| direct_default | quiet | 0% | 0% | 0% | 0% | 0 | 0 | 0 | 22 | - |
| direct_relative | quiet | 69% | 12% | 69% | 69% | 0 | 0 | 0 | 23 | - |
| direct_relative_short_block | quiet | 73% | 12% | 73% | 73% | 0 | 0 | 0 | 34 | - |
| sidecar_default | rain | 46% | 38% | 50% | 50% | 0 | 77 | 6 | 23 | 392 |
| sidecar_short_block | rain | 54% | 42% | 42% | 42% | 322 (3 of 4 before 30 s) | 83 | 19 | 34 | 351 |
| direct_default | rain | 46% | 0% | 46% | 46% | 81 | 0 | 0 | 22 | - |
| direct_relative | rain | 65% | 4% | 65% | 65% | 161 | 77 | 6 | 23 | - |
| direct_relative_short_block | rain | 65% | 4% | 69% | 69% | 564 (5 of 7 before 30 s) | 83 | 19 | 34 | - |

Every upload was received in every cell. The sidecar drained within 3-11 s of the last upload in every cell.

What the per-kind breakdown shows (full table in the sweep's markdown output):

- **Chips (12 ms, shorter than a 20 ms frame) are what the frame-RMS trigger loses.** On the sidecar's default, the faintest chip admitted is 28 dB and a chip straddling a frame or upload boundary is never admitted. With short blocks, both alignments are admitted from 20 dB at the quiet site.
- Syllables and sustained calls are admitted from about 20 dB on every relative-trigger configuration. Short blocks neither help nor hurt them.
- Direct ingest with its relative trigger on admits about as much as the sidecar with short blocks. That is because its trigger sees each 20 ms frame, while the sidecar's absolute gate looks at the 80 ms window ending at each upload.
- In rain, the direct default's absolute 0.001 gate admits loud calls (46%) because the rain floor is about 4x higher. At the quiet site it admits nothing.

## Not about admission, but visible here

- **Direct-ingest solves are mostly wrong under E7's settings.** Solved is 4-12% against 65-73% admitted. Bearing errors run 10-126° on stored "localized" detections. E7's `MINIMAPPR_LOCALIZATION_SRP_GRID_RESOLUTION_M=0.5` / `SEARCH_PADDING_M=2.0` suit the sidecar; the Python SRP grid search likely clips a source 30 m out to the grid edge. Not investigated further.
- The sidecar renders the classification window about once per second with no energy gate (`birdnet_omni_fallback`). Its omni coverage is continuous, unlike the Python scanner's 21 s window every 30 s behind an absolute gate. With a constant classifier these renders say nothing about recall, so they are reported as `periodic omni coverage` and left out of the stages.
- Sidecar event triggers emit several manifests sharing one window centre. The sweep groups them, so counting manifests overstates triggers.

## Method

- **Fixtures** (`tests/faint_admission_sweep_fixtures.py`): a single tetra node from E7, with the source 30 m away.
  - Calls: a 12 ms FM chip, a 60 ms FM syllable and a 1 s vibrato whistle. Each is placed inside one frame and centred on an upload boundary, at 4 steps. Two syllables land inside and just past the 1 s warm-up. A 20 s noise-only tail follows.
  - Backgrounds: quiet is MEMS self-noise at 2.5e-5 RMS. Rain is a 1e-4 floor plus about 150 raindrop clicks/s per microphone, independent per microphone, 2.2e-4 RMS in total.
  - The SNR is in-band (400-3200 Hz) at the nearest microphone, over the background's own in-band RMS.
  - All of this is synthetic: the repo holds no held-out field recordings.
- **Backends**: `run_streaming_scene_through_full_app(ingest_backend=...)` streams byte-identical firmware uploads either to the real sidecar or to the app's direct `/api/v1/ingest/binary`. Direct ingest uses `tests/realistic_scene_direct_ingest.py`. Both use a constant bird classifier.
  - Sidecar manifests are followed live (`tests/sidecar_manifest_collector.py`), because the 512-event replay ring overflows on a 2-minute run.
  - The harness waits until the sidecar has solved up to the end of the capture. Without that wait, a loaded machine left the last ~30 s unscored in a first run.
- **Stages** (`tests/faint_admission_sweep.py`):
  - received: every covering upload was accepted.
  - admitted: an event trigger fired within one localization window of the call.
  - solved: bearing within the tier scorer's 10°. For the sidecar this comes from the solve manifest. For direct ingest it comes from the stored localized detection, the only solve that path exposes.
  - classified: a trigger-driven detection stamped within the call carries the label.
  - stored: that detection is localized.
- **False triggers**: triggers outside every call's window (0.5 s before to 2 s after) per hour of that exposure. The app runs give only 45 s of exposure (1 trigger = 80/h). The resolution figure is therefore an offline replay of the Python trigger decision over 20 min of each background (`tests/faint_admission_offline_replays.py`). Its relative-trigger decisions equal the Rust port's (parity goldens). It does not model the sidecar's absolute gate, which uses 80 ms windows instead of frames.
- **Omni**: `ContinuousOmniScanner._scan_node` replayed offline on the sweep capture at the scanner's startup phase and three more phases. The full-app runs keep it off because it schedules on wall time while the harness streams at 2x.
- **Reduced for run time**: 4 SNR steps instead of 5, a 20 s noise tail instead of 30 s, and one node. Whole sweep under 18 min at light load; the first run at load 15-25 took 23 min.

## Candidate semantics (same in Python and Rust)

Short-block excess (`ingest_relative_trigger.py`, `minimappr-core/src/stage1/noise_floor_relative_trigger.rs`):

- The frame's loudest 5 ms block on any channel is measured. Blocks tile from sample 0, and one extra block ends at the last sample. That level is judged against the node's floor, which still follows the whole-frame level.
- The bar is `snr_db` plus 1.5 x its own slow mean excess of non-triggering frames.
- The result is OR'd with today's frame decision, so every frame that triggers today still does.
- It only acts with the relative trigger on. The parity goldens in `tests/test_attribution_trigger_cross_language_parity.py` (`relative_trigger_short_block`, `peak_short_block_rms`) hold both implementations to the same decisions.

Clearest-channel omni gate (`omni_scanner.py`): the scanner gates and classifies the highest-RMS channel instead of the channel mean.
