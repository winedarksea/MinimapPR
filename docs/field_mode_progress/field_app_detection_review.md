# Field app review · shared bird detections

12 December 2026 · `daeb1165` · Android, shared Kotlin, Rust FFI and mesh

I’d start by making sure **a group can follow two birds calling in the same three-second window**. Each listener should see the same individual, species evidence, time and location quality. A listener without the model should still know the bird's name. A new call should never inherit an old pin just because the species matches.

## What the tests say

All 279 shared JVM tests, 78 Rust FFI tests and 27 standard mesh tests passed. The standard mesh tests use simulated arrival times. **Six of nine rendered-audio tests failed.** Only one Android phone was connected, so the review did not include a live group trial.

I ran the [rendered-audio suite](../../minimappr-mesh-sim/tests/audio_entity_scenarios.rs) on the [19 fixed seeds](../../minimappr-mesh-sim/src/seeded_random.rs). A pass means the entire scene met its assertions. Outdoor recognition accuracy remains unmeasured. The [simulator](../../minimappr-mesh-sim/src/audio_clip_localizer.rs#L56) runs the real onset localizer but uses a classifier that knows which simulated calls are present. The [entity scenarios](../../minimappr-mesh-sim/src/scenarios/entity_scenarios.rs#L90) also enable label reconciliation, which the [field defaults](../../minimappr-core/src/mesh/config.rs#L486) leave off.

| Rendered scene | Seeds passing | What happened |
| --- | ---: | --- |
| [Robin and tanager calling 0.6 s apart](../../minimappr-mesh-sim/src/scenarios/entity_scenarios.rs#L167) | 0/19 | 10 duplicate-entity failures, 4 missing birds, 4 excessive position errors, 1 wrong species |
| Two birds answering each other | 5/19 | 12 duplicate-entity failures and 2 excessive errors. Seed 42 missed by 44.82 m |
| Four chickadees with echoes | 0/19 | 11 failures involving echoes and 8 involving duplicates |
| One bird with weak and strong bouts | 18/19 | One seed localized only one bout. This scenario lowers the localization threshold to 0.20 |
| Quiet and loud wren calls | 10/19 | All nine failures had zero unlocalized bouts. The test expects some, so these failures need separate interpretation |
| Phones along a trail | 15/19 | Four fixes landed 24–31 m away, outside their reported regions. The tracker can still suppress these fixes |
| Two-phone caller identity | 19/19 | Both birds remained distinct without pinpointing |
| Two-phone bearing | 19/19 | All 133 cone estimates fell within twice their reported standard deviation. The two possible sides remain ambiguous |

The two-phone result is worth preserving. Keep both possible directions and their uncertainty visible. For three or more phones, compare the current [300 Hz onset frames](../../minimappr-core/src/onset_clustering/config.rs#L88) with wider-band timing over short onset windows and the existing clip-level spatial search. The [earlier failure traces](closeout_D.md#L118) show how an incorrect initial location can guide the later fit to the wrong answer. Score the alternatives on separate sites and recordings. Include cases where a phone is moving, pocketed, late or missing. No candidate has earned a default change from this run.

## Highest-priority findings

### 1. A species name can be attached to several unrelated positions

The [phone host](../../minimappr-ffi/src/mesh_device_chirp_runtime.rs#L53) creates the localizer without the [per-source classifier](../../minimappr-core/src/mesh/onset_clip_set_localizer.rs#L195) that the simulator supplies. With multiple sources, [attribution skips an unanswered request](../../minimappr-core/src/mesh/call_attribution.rs#L126). The [tracker](../../minimappr-core/src/mesh/host_entity_tracking.rs#L195) then uses the same window-wide species scores for every unresolved source. A robin and a wren can both receive the robin's label.

Keep the window's candidate species visible, but leave unresolved positions unnamed. Associate per-phone scores and onsets with each source. When evidence conflicts, request a bounded reclassification on the phone with the clearest recording, using the original buffered audio. Keep inference off the capture thread. Test a two-species mixture with the Android classifier bridge and verify that a missing answer never copies the stronger species onto both positions.

### 2. The newest call can point to a different bird

[LiveSceneBuilder](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveSceneBuilder.kt#L38) suppresses directions and nearby rings by species. [LiveSpeciesCards](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveSpeciesCards.kt#L63) uses the first matching position for the row. If robin A has a pin and robin B calls near another phone, the card can combine B's age and score with A's position. The same problem applies to unnamed sources.

Carry the host's [call-to-entity associations](../../minimappr-core/src/mesh/host_entity_tracking.rs#L36) into the shared picture. Key shapes by entity and call, group by species only in the list, and give each location its own time. Test one pinned robin, another with only a direction and a third recent unlocated call. Tapping the species should reveal all three without assigning the last call to the pin.

### 3. Phones can all skip a call

The [host](../../minimappr-core/src/mesh/host_state_machine.rs#L253) rotates classification among close phones using a general capability flag. A [joiner with any model](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/session/SessionClassifierChainRuntime.kt#L20) qualifies, even if it has only bundled models and the host selected BirdNET alone. Its [effective plan](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/classify/FieldClassifierChainPlan.kt#L68) can then be empty. Other phones [discard off-duty windows](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/session/FieldSessionController.kt#L176).

I also reproduced a boundary case in the [rotation function](../../minimappr-core/src/mesh/classification_rota.rs#L62). With two ranked phones, identity clocks and default 1.5 s slots, window starts at 4.501 s and 4.499 s gave **both phones off duty**. The [FFI uses window start](../../minimappr-ffi/src/mesh_device_classification.rs#L110), which can vary even when the same call is present.

Assign duty per runnable model, including dependencies. Allow redundant work around slot boundaries and a bounded backup when the assigned phone misses the trigger or is busy. Deduplicate reports at the host. Test both timing orders, one missing model, and a call audible only to the backup.

### 4. Agreement between phones cannot promote a faint call

The [phone reports BirdNET at 0.25](../../minimappr-core/src/classifier_chain/field_phone_chain_defaults.rs#L43), while the [matcher](../../minimappr-core/src/mesh/event_matcher.rs#L253) requires a single report of at least 0.50 to start localization. I fed it three aligned reports of one species at 0.40, 0.41 and 0.45. It merged them into one call that remained ineligible for [clip requests](../../minimappr-core/src/mesh/call_pipeline_intake.rs#L111).

Keep the strong single-phone route. Test an additional route for repeated agreement from distinct phones with compatible onsets and bands. Limit the extra clip budget and measure false positions alongside added faint-call recall. Overlapping windows from one phone must count once. A decision to fetch clips should never by itself increase the displayed species confidence.

### 5. GPS uncertainty can hide a precise relative location

The [host contour](../../minimappr-core/src/mesh/fix_contour.rs#L93) includes GPS translation and rotation. [Live](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveSceneFrameResolution.kt#L62) subtracts the viewer's position and rotates toward a partner, yet [gates positions](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveSceneBuilder.kt#L60) using that world contour. A 2 m per-axis translation uncertainty alone produces a 4.93 m radius at the [2.465 multiplier](../../minimappr-core/src/mesh/config.rs#L397), exceeding Live's 3 m limit even with perfect relative geometry.

Publish separate relative and geographic uncertainties. Account for the phone layout and axis uncertainty in the relative view. Keep the full world contour for a north-up view, and expire stale [GNSS observations](../../minimappr-core/src/mesh/host_sync_pipeline.rs#L121) using their capture sample times. Test that common translation error changes geographic confidence while the same relative fix remains visible. Until orientation and reflection are resolved, show a named reference line everyone can identify.

## Make the session mean the same thing on every phone

| User experience | Evidence and recommended change |
| --- | --- |
| A phone can help locate a bird but display only its numeric label | [Android loads the label table once](../../field-app/shared/src/androidMain/kotlin/com/minimappr/field/session/AndroidFieldSessionRunner.kt#L216) from [local model files](../../field-app/shared/src/androidMain/kotlin/com/minimappr/field/classify/AndroidFieldSessionLabelNames.kt#L31). Share versioned names and taxonomic groups for observed labels, or distribute the label index independently. Verify a joiner without BirdNET sees the same names as the host. |
| Changing models while listening appears to work immediately | [Settings edits](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/settings/FieldSettingsController.kt#L47) update saved preferences. The [running host](../../field-app/shared/src/androidMain/kotlin/com/minimappr/field/session/AndroidFieldSessionRunner.kt#L229) publishes the launch selection. I found no Android caller of [the live update API](../../minimappr-ffi/src/mesh_device_session_settings.rs#L285). Show pending changes as “Next session” or publish an explicit update and show which phones have adopted it. |
| Selecting an additional sound category can displace a bird | The [Drone detection switch](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/settings/FieldSettingsScreenConfiguration.kt#L27) enables YAMNet and its head. [YAMNet also reports general classes](../../field-app/shared/src/jvmCommonMain/kotlin/com/minimappr/field/classify/FieldClassifierChainMemberRunner.kt#L69). The [matcher](../../minimappr-core/src/mesh/event_matcher.rs#L226) folded same-anchor reports from BirdNET and YAMNet into one call in my probe. The [picture](../../minimappr-ffi/src/session_picture_calls.rs#L97) picks the largest raw score across models. Let hosts choose reportable sound categories independently of which models run. Keep specialized and generic evidence separate and avoid ranking unrelated scores against one another. |
| Enabling another classifier still leaves the bird trigger in charge | The [Android setup](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/session/FieldSessionIdentity.kt#L60) always selects Birds. I tested a 1 s smoothly tapered tone after 3 s of noise. At 700 Hz the [bird trigger](../../minimappr-core/src/stage1/configuration.rs#L98) stayed closed. At 3 kHz it opened. The lower-band mode opened for both. This tests the trigger only. Validate low-pitched birds and mixed settings with recordings before changing defaults. |
| The status says “pinpointing” even when the phones are in a line | [Live status](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveStatusModel.kt#L70) counts drawn phones. [Old layouts remain in the picture](../../minimappr-ffi/src/session_picture.rs#L240), and a [past bearing can place a partner](../../field-app/shared/src/commonMain/kotlin/com/minimappr/field/ui/live/LiveSceneFrameResolution.kt#L88). Show current clock health, fresh geometry and the last call's actual result separately. Suggest moving one phone off the line when the geometry is ambiguous. |

## Protect capture and use the best recordings

- The [host tick and capture push](../../minimappr-ffi/src/mesh_device.rs#L340) take the same mutex. A [tick can solve several pending calls synchronously](../../minimappr-core/src/mesh/call_pipeline.rs#L348). This is a latency risk. I did not measure a resulting audio gap. Time lock waits and capture overruns under dense playback. Follow the existing chirp-search pattern of copying inputs, solving outside the lock and checking clock and layout epochs before applying results.
- [Phone clip readiness](../../minimappr-ffi/src/node_rolling_audio_buffer.rs#L110) ignores the requested band, reports 0 dB above the floor and always claims clean audio. Clips have no motion frames. Measure relative in-band contrast and handling noise over the requested samples, carry motion at the call time, and distinguish unknown from verified clean. Use these measurements to rank clips alongside geometry. Preserve a quiet, well-placed phone that helps constrain the fit.

## Next field trial

Use a measured triangle plus a fourth phone as a check. Play two known bird calls at surveyed positions, first separately and then overlapping. Repeat with two individuals of the same species, a quieter caller, a phone with no BirdNET files, a moving phone and a dropout. Repeat the same playlist on Wi-Fi and relay. Include quiet intervals to measure false reports.

Score each scripted call from trigger through the final view on every phone. Record the fraction named correctly, the fraction with a usable position, duplicate and missed callers, wrong-source labels, median and 95th-percentile error, coverage of reported regions, time until all phones agree, and capture gaps. Count abstentions separately from wrong confident pins. Keep the first site for tuning and reserve the second site for evaluation.

### Reproduce the automated checks

Run from the repository root. The rendered suite is opt-in and currently returns a failing status. To isolate a large position error, set `MINIMAPPR_SIM_SEED=42` and add `countersinging_pair` before the final command's `--`.

```sh
field-app/scripts/gradlew_local.sh :shared:jvmTest
cargo test --locked -p minimappr-ffi
cargo test --locked --release -p minimappr-mesh-sim --test pr_seeds
cargo test --release -p minimappr-mesh-sim --test audio_entity_scenarios -- --ignored --nocapture
```
