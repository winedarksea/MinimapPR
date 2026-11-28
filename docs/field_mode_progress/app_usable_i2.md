# Field app usable — I2 classifier chain runtime (Kotlin)

Branch `field-app-usable-i2`. Owns `shared/.../classify/*` (all source sets), `session/FieldSessionClassifierBridge.kt`,
`session/FieldClassificationWindowSink.kt`, classify tests, `androidApp/src/androidTest/.../classify/*`.

## What landed

The classifier worker now runs the phone's classifier chain. It still uses one thread, and it still drops new windows while
one is in flight. For each accepted window it runs the enabled members of the current plan in order:
1. **BirdNET**: `BirdnetV3OnnxClassifier`. Its numerics are unchanged. It reports with `classifierModelId` 3.
2. **YAMNet**: `YamnetOnnxClassifier`. Its input is the PCM for model id 4 (16 kHz, gain-conditioned by Rust). It runs
   `scores [N,521]` and `embeddings [N,1024]` and takes the patch mean as the clip score. The top
   `rankedSoundEventCount` (5) classes are ranked, and the ones at or above the member `minConfidence` are reported with
   `sessionLabelId(4, row)`.
3. **Drone head**: `DroneHeadOnnxClassifier`. It takes all of YAMNet's embedding rows for the window in one batch and
   outputs `Identity:0` softmax rows. Those rows go to FFI `embeddingHeadClipDecision(probs, labels, negativeLabel,
   member gates)`, with the labels and negative label read from `drone_head.metadata.json`. The winner is reported with
   `sessionLabelId(5, row)` at the clip-mean confidence. When Rust returns "unknown", nothing is reported. The negative
   class is never ranked.

The plan is read once per window on the worker thread. Adopting new settings or changing a threshold therefore takes
effect on the next window, with no model reload. A member that leaves the plan has its model released. Every model is
released when the worker exits.

### Public API (classify/)
| Type | Where | Notes |
|---|---|---|
| `FieldClassifierModelIds` | common | 3 / 4 / 5; a test pins them to the Rust default chain |
| `FieldClassifierChainMemberPlan(memberId, classifierModelId, minConfidence, minFrameFraction?, ambientMargin?, minMeanConfidence?, parentMemberId?)` | common | `embeddingHeadGates` gives the FFI gates |
| `FieldClassifierChainPlan(members)` | common | `EMPTY`, `birdnetOnly(t)`, **`fromChainJson(json)`** (enabled members, via `parseFieldPhoneClassifierChain`), **`fromSessionSettings(settings, referenceChainJson = default)`** (`classifierMembers` minus `locallyMissingClassifierModelIds`; member ids and the embedding parent come from the Rust default chain) |
| `fun interface FieldClassifierChainPlanSource { currentPlan() }` | common | `fixed(plan)` |
| `fun interface FieldClassificationWindowPcmProvider { pcmForClassifierModel(id: UShort) }` | common | the sink and the worker now take this in place of `() -> FloatArray` |
| `FieldClassifierModelLifecycle` | common | `currentAvailability / ensureLoaded / release`; `FieldSpeciesClassifier` now extends it |
| `FieldSoundEventClassifier`, `FieldEmbeddingHeadClassifier`, `FieldEmbeddingFrames`, `FieldEmbeddingHeadLabels`, `YamnetClassMap` | common | |
| `FieldChainMemberModelFiles` (`fromModelStore(store, memberId, fileNames)`) | common | files are re-resolved through K1's store on every check, so a model downloaded or pushed mid-run is picked up |
| `FieldClassifierAvailability.ParentMemberUnavailable(parentMemberId)`, `.NoChainMembers` | common | wire names `parent_member_unavailable`, `no_chain_members` |
| `ScoredSpecies.classifierModelId` (default 3), `FieldWindowClassificationReport.memberId / classifierModelId` | common | additive, defaulted |
| `FieldChainMemberClassifierStatus` + `FieldClassifierStatus.members` | common | per member: availability, classified, with-detections, skipped, failed, pcm-unavailable and report-failed counts, plus last / mean / max inference ms |
| `JsonObjectBuilder.putClassifierChainMembers(status)` | common | additive `"members": [...]` block for the classifier JSON |
| `FieldSessionLabelNameLookup(birdnetNames, yamnetClassMap?, droneHeadLabels?) : FieldSpeciesNameLookup`, `sessionLabelClassifierModelId(id)` | common | names by label space; YAMNet and drone labels get a non-`Aves` taxon group, so the existing Live split puts them under "Other sounds" |
| `FieldClassificationWorker(planSource, stageFactory, configuration, chainConfiguration, eventLog, onWindowClassified, nanoTime)` | jvmCommon | the old `(FieldSpeciesClassifier, configuration, …)` constructor is kept (BirdNET only, at `reportScoreThreshold`) |
| `FieldClassifierChainStage { Species, SoundEvents, EmbeddingHead }`, `fun interface FieldClassifierChainStageFactory` | jvmCommon | |
| `AndroidFieldClassifierChainStageFactory(modelStore, configuration, chainConfiguration)` | android | keyed by model id; every file comes from `FieldModelStore.resolvedFile` |
| `BirdnetV3OnnxClassifier.fromModelStore(store, configuration)` | android | `forApplicationModelDirectory` / `modelDirectory` are kept for FieldReadinessProbe and the BirdNET instrumented test |
| `YamnetOnnxClassifier(.fromModelStore)`, `DroneHeadOnnxClassifier(.fromModelStore)` | android | |
| `loadFieldSessionLabelNameLookup(modelStore)` | android | reads label files only, never a model; call it off the main thread |

### Status semantics (FIELD_SERVICE / SESSION_PICTURE keys keep their meaning)
The top-level fields of `FieldClassifierStatus` are **unchanged for the default BirdNET-only chain**. With several
members they count windows:
- classified: any member classified the window;
- failed / pcm-unavailable / report-failed: any member hit that outcome;
- skipped-unavailable: no member could run.

Latency is the sum over the chain's members. `availability` is that of the first member in the plan, or
`NoChainMembers` when the plan is empty.

A member whose file is not Ready reads as `ModelMissing(["yamnet/yamnet.onnx", …])`, and its windows are counted as
skipped. Nothing substitutes for it. The drone head without YAMNet in the plan reads as `ParentMemberUnavailable` and is
never loaded. When YAMNet produced nothing for a window (fetch failed), the drone head skips that window without loading.

events.jsonl:
- Each `classification_window` line now covers one member and carries the additive keys `member_id` and
  `classifier_model_id`. For the BirdNET-only chain there is still one line per window, with the same outcomes.
- A window with an empty plan logs `skipped_no_chain_members`.
- `classifier_state` lines gain `member_id` / `classifier_model_id`.

## How integration constructs it (I1 / orchestrator) — needed changes in files I2 does not own

1. **`FieldSessionController.offerClassificationWindow`** (I1): the provider lambda must use the model id. It still
   compiles unchanged through SAM conversion, but until this change it returns the 32 kHz window for YAMNet, which then
   fails the length check (counted as `failed`, never mis-scored):
   ```kotlin
   sink.offerClassificationWindow(window) { classifierModelId ->
       check(!closed.value) { "session closed before the window was classified" }
       device.classificationWindowPcmLeF32ForModel(event.firstDeviceSampleIndex, event.sampleCount, classifierModelId).float32LittleEndianToFloatArray()
   }
   ```
2. **`FieldSessionController.reportClassification`** (I1): pass the model id. The bridge guarantees one model per call.
   Until this change, YAMNet and drone reports are refused by the FFI label-space check and counted as `report_failed`:
   ```kotlin
   device.reportClassification(monotonicNanoTime(), window, scores, reportedSpecies.first().classifierModelId)
   ```
   (It currently catches only `NotInSession`. A label-space `InvalidArgument` would surface in the bridge as
   `report_failed`, which is correct.)
3. **`AndroidFieldSessionRunner`** (I1): build the bridge from the chain. Use one plan source for host, joiner and solo,
   because a host's `sessionSettings()` comes from its own chain, and the source also follows later epochs:
   ```kotlin
   val bridge = FieldSessionClassifierBridge(
       planSource = { sessionController.device.sessionSettings()?.let { FieldClassifierChainPlan.fromSessionSettings(it) } ?: FieldClassifierChainPlan.EMPTY },
       stageFactory = AndroidFieldClassifierChainStageFactory(modelStore, configuration.classifier),
       configuration = configuration.classifier,
       eventLog = eventLog,
   ) { window, species -> sessionController.reportClassification(window, species) }
   ```
   - The plan source is first read in `bridge.start()`, which must stay after the controller exists. It already does:
     `bridge?.start()` follows `sessionController = …`.
   - Alternative for a host that wants to bypass session settings:
     `FieldClassifierChainPlanSource.fixed(FieldClassifierChainPlan.fromChainJson(chainJson))`.
   - `canClassify` and `availableClassifierModelIds` come from the store: the ids of members whose state is Ready.
   - Species names: `scope.launch(Dispatchers.IO) { mutableSpeciesNames.value = loadFieldSessionLabelNameLookup(modelStore) }`
     replaces the pushed-dir `loadBirdnetV3NameLookup`.
   - The no-bridge `modelMissingClassifierStatus` path can stay for "no member Ready". With the plan approach, the bridge
     can also just run, and its status then shows ModelMissing per member.
4. **`FieldSessionPictureJson.classifierBlock`** (orchestrator, session/): add `putClassifierChainMembers(status)`. This
   makes per-member timing visible in SESSION_PICTURE for the bench's per-model inference and thermal step.
5. **`FieldReadinessProbe`** (androidApp) still checks the pushed BirdNET path. It may switch to the store (K1 note).

## Needed from ui/live (report only; not edited)
- Drone detections fall under "Other sounds" (taxon group `Drone head`), like every non-`Aves` label. If the Live screen
  should show a drone more prominently, `FieldSoundCategory` needs a case for it. It can call
  `sessionLabelClassifierModelId(labelId) == FieldClassifierModelIds.DRONE_HEAD`, or compare `taxonGroup` with
  `FieldSessionLabelNameLookup.DRONE_HEAD_TAXON_GROUP`.
- `isHumanVoice` checks only BirdNET's `Homo sapiens`. YAMNet's speech classes ("Speech", "Conversation", …) are not
  flagged. They can never reach the notification, which requires `Aves`, but the Live list shows them under
  "Other sounds".
- The "Bird model missing / failed" chip reads the top-level `availability`, which is the first plan member's. With
  BirdNET switched off and YAMNet on, the wording would be wrong. Per-member chips from `status.members` would be exact.

## Tests
- commonTest: `FieldClassifierChainPlanTest` (6), checked against the real Rust chain and registry; `FieldSessionLabelNamesTest` (4).
- jvmTest:
  - `FieldClassifierChainWorkerTest` (8). It uses fakes for the ONNX models and real Rust for label ids and the drone
    frame vote. Cases:
    - run order and PCM per model id; the drone head fetches none;
    - reports in each label space;
    - member gates;
    - ambient ⇒ no drone;
    - parent missing ⇒ never loaded;
    - YAMNet fetch failure;
    - missing YAMNet model;
    - per-window plan with release of a departed member;
    - a 32 kHz window sent to YAMNet fails;
    - member JSON.
  - `FieldSessionClassifierBridgeChainTest` (1): one report per detecting member, carrying the same window and a single
    model id.
  - `YamnetBundledClassMapTest` (1): the bundled CSV has 521 rows and Crow at row 112.
  - The existing `FieldClassificationWorkerTest` (9) and the session loopback tests pass unchanged on the BirdNET-only
    constructors.
- androidTest (the orchestrator runs it on device): `YamnetDroneHeadOnDeviceTest`.
  - The bundled YAMNet resolves through the store and loads with 521 classes.
  - The crow fixture (`amcr_caw_xc682428.wav`) runs through the real chain worker 1 + 3 times. YAMNet must report "Crow",
    and the drone head must not report "drone". It logs per-member inference ms under `FieldClassifierBench`.
  - Expected values come from the laptop reference (Python ORT on the same assets): Crow 0.82, drone head mean ambient
    0.99.
- Verification (2026-11-28): `:shared:jvmTest :shared:testDebugUnitTest :androidApp:assembleDebug
  :androidApp:assembleDebugAndroidTest` BUILD SUCCESSFUL. jvmTest: 195 tests, 0 failures. testDebugUnitTest: 123 tests,
  0 failures. The androidTest APK builds; it has not been run on a device.

## Deviations / notes
- **Thresholds.** BirdNET is now gated by its plan `minConfidence` (0.25 in the phone chain, which equals the old
  `reportScoreThreshold`). The legacy constructors keep `reportScoreThreshold`.
- **Joiner plan.** Locally missing models are dropped from the plan, as briefed, so they do not appear in
  `status.members`. The `SessionModelMissing` notice covers them.
- **Model-store paths in `ModelMissing`.** `ModelMissing` now names `<member>/<file>`, not absolute paths, for the
  store-backed and pushed-dir BirdNET alike.
- **Drone gain profile.** The drone head's metadata says it was trained at `yamnet-prep-v1` (32x). The Rust YAMNet window
  uses the 32x server profile (wave 2 decision), so the two agree.
- **Cut order.** Nothing was cut. The drone runtime landed.
