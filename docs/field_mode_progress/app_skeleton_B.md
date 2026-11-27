# App skeleton, Phase B: on-phone classifier (Kotlin) — 2026-11-27

Branch `field-app-skeleton-classifier`, to be merged into `field-app-skeleton`. No Rust or FFI changes: it builds and tests against FFI surface v3. Nothing is wired into the session or UI yet; Phase D does that.

## Status: done, tested on both phones

| Piece | File |
| --- | --- |
| Interface, `ScoredSpecies`, `FieldClassifierAvailability` | `field-app/shared/src/commonMain/.../classify/FieldSpeciesClassifier.kt` |
| V3 label CSV parser, top-K ranking | `commonMain/.../classify/BirdnetV3LabelTable.kt` |
| Status, window key, per-window report, `wireName` | `commonMain/.../classify/FieldClassifierStatus.kt` |
| One-thread worker (drop-while-busy, events.jsonl) | `jvmCommonMain/.../classify/FieldClassificationWorker.kt` |
| ONNX Runtime classifier | `androidMain/.../classify/BirdnetV3OnnxClassifier.kt` |
| Config | `FieldClassifierConfiguration` in `FieldAppConfiguration.kt` (`FieldAppConfiguration.classifier`) |
| Event types | `classifier_state`, `classification_window`, `classification_drop` in `FieldRunEventTypes` |
| Fake for JVM tests | `commonTest/.../testsupport/FakeFieldSpeciesClassifier.kt` |
| Model push | `field-app/scripts/push_birdnet_model.sh [serial]` |
| Device test | `androidApp/src/androidTest/.../classify/BirdnetOnDeviceClassificationTest.kt` (+ `FixtureAudio.kt`: WAV reader, windowed-sinc resampler, loudest window) |

## I/O contract (same as the PWA)

These match `field-birdnet-interop.js` and `birdnet_v3.md`, and were checked against the model with desktop onnxruntime:

- **Input:** `input` float32 `[1, 96000]`, raw 32 kHz PCM at ±1 full scale. There is no normalisation, because the spectrogram is computed inside the graph.
- **Output:** `predictions` `[1, 11725]`. These are already probabilities: the sigmoid is in-graph, so they are not logits. `embeddings` is not requested.
- **Labels:** `label_id` is the 0-based data-row index of `BirdNET+_V3.0_Global_12K_Labels.csv`. The parser checks that `ix` equals the row index, and finds columns by header name. Like the PWA, it uses `common_name`, not `common_name_en`.
- **Model files:** the model is `BirdNET+_V3.0_Global_12K_FP16_pruned.onnx` (72 MB, Zenodo 3.0.1). It is the same file `scripts/fetch_birdnet_v3.py` pins, kept in the main checkout's `data/models/birdnet_v3/`.
- **ONNX Runtime:** `com.microsoft.onnxruntime:onnxruntime-android:1.31.1`, CPU execution provider, `ALL_OPT`. The session is created from the file path, so the model never sits on the Java heap.

## Measured on device (robin fixture, loudest 3 s, idle phone, no capture running)

The top species is **American Robin** (label 11173) on both phones:

- Pixel 7a: 0.904
- A03s: 0.902
- Desktop ORT on the same window: 0.905

The next four species are identical on all three.

**Load time and memory (default 4 threads)**

| Device | Model load | First inference | Native heap after load | PSS |
| --- | --- | --- | --- | --- |
| Pixel 7a (GS201) | 1.26 s | 187 ms | +146 MB | ~254 MB |
| Samsung A03s (MT6765) | 2.9–3.0 s | 735 ms | +166 MB (214 MB after runs) | ~245–255 MB |

**Steady-state inference per 3 s window (median of 5 runs, ms) by `intraOpThreadCount`**

| Device | 1 thread | 2 threads | 4 threads (default) | 6 threads |
| --- | --- | --- | --- | --- |
| Pixel 7a (GS201) | 221 | **136** | 163 | 141 |
| Samsung A03s (MT6765) | 1800 | 994 | 628 | **553** |

**Verdict:** the A03s keeps up. At 4 threads a 3 s window takes about 0.6 s, a duty cycle of about 20%. The plan's "A03s too slow" risk is retired for an idle phone. It has not yet been measured with capture, the Rust tick and transport running together; Phase D or the live run should read `meanInferenceMilliseconds` and `droppedBusyWindowCount` from the worker status.

On the worker path, the first window's queue wait (which includes the lazy load) was 1.2 s on the 7a and 2.7 s on the A03s. A window offered while busy was dropped in under 5 ms.

**Re-running the measurement**

```
field-app/scripts/push_birdnet_model.sh <serial>
adb -s <serial> shell am instrument -w [-e intraOpThreads N] \
  -e class com.minimappr.field.android.classify.BirdnetOnDeviceClassificationTest \
  com.minimappr.field.test/androidx.test.runner.AndroidJUnitRunner
adb -s <serial> logcat -d -s FieldClassifierBench
```

## Tests

- `:shared:jvmTest`, all green:
  - `BirdnetV3LabelTableTest` (5 tests): quotes, header lookup, `ix` mismatch, missing column, ranking;
  - `FieldClassificationWorkerTest` (6 tests): threshold split, drops while busy without fetching PCM, model missing then pushed mid-run, sticky load failure, inference failure, stop releases the model on the worker thread.
- Device tests on both phones: `BirdnetOnDeviceClassificationTest` (2 tests: direct robin plus latency; worker lazy load, robin report and busy drop). `FieldAppSmokeTest` still passes on the 7a.

## Deviations

- **Worker location.** The worker lives in `jvmCommonMain`, not `commonMain`, because it needs a real thread. It is still testable on the host JVM.
- **Resampler.** The 48 → 32 kHz resampler exists only in the test (`FixtureAudio.kt`). It uses the same Kaiser-sinc constants as `birdnet_input_resampler.rs`. Production input arrives at 32 kHz from Phase A's `classification_window_pcm`.
- **APK size.** The debug APK grows by about 31 MB (`libonnxruntime.so` is 34 MB uncompressed, arm64 only). A reduced-ops ORT build could shrink this later.
- **No silence/NaN guard.** There is none on the phone, matching the PWA. V3.0.1 handles all-zero input. Phase A's windows come from real capture.

## Open items (for D and later)

- **Wiring.** Construct `BirdnetV3OnnxClassifier.forApplicationModelDirectory(context, cfg.classifier)` plus a `FieldClassificationWorker` per run, owned by the session runner. Call `start()` and `stop()` with the run. On `ClassificationWindowReady`, call `offerWindow(key) { device.classificationWindowPcm(first, count) }`; the PCM is fetched only for accepted windows. In `onWindowClassified`, call `report_classification` for `reportedSpecies`, after marshalling to wherever the FFI device may be called from.
- **Solo mode.** Solo also classifies, by the same path.
- **dumpsys and UI.** Use `status.value`: `availability.wireName`, the counts and the latency fields.
- **Uninstall wipes the model.** `adb uninstall` deletes `Android/data/com.minimappr.field/` along with the model; `install -r` keeps it. Re-run the push script after an uninstall.
- **Not yet measured:** latency under the full live load (capture, tick, Wi-Fi), and thermal throttling over a long run on the A03s.
- **Thread count.** The 7a is fastest at 2 threads. Consider a per-device thread count once there is live data.
