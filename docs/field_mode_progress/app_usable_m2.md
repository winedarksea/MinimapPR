# Field app usable — M2: YAMNet ONNX export (Python)

Branch `field-app-usable-m2`. Owned: `scripts/export_yamnet_onnx.py`,
`tests/test_yamnet_onnx_export_parity.py`, this note.

## Gate: GO

tf2onnx 1.17 converts the bundled SavedModel (`minimappr/assets/yamnet`, tfhub
`google/yamnet/1`) **with the in-graph log-mel front end** at opset 17. The STFT
becomes a DFT-as-MatMul (no `DFT`/contrib op), the graph loads and runs on
onnxruntime's CPU execution provider, and parity with the SavedModel holds on
every clip tried. No Rust log-mel port is needed.

## What landed

`scripts/export_yamnet_onnx.py [--output-dir DIR]` (default `field-app/build/models/`,
which is gitignored by `field-app/.gitignore: build/`):

1. Runs tf2onnx in a child process on the `serving_default` signature.
2. Renames outputs to `scores` / `embeddings` / `log_mel_spectrogram`, gives
   intermediate tensors and nodes positional names (tf2onnx's own names come from
   counters that change between runs, and a fixed `PYTHONHASHSEED` does not fix
   that), drops the unused `ai.onnx.ml` opset import, adds metadata props
   (source SHA-256, input layout, preprocessing fingerprint/gain values), and runs
   `onnx.checker` and a CPU-EP smoke run.
3. Copies `data/models/drone_head.onnx` + `drone_head.metadata.json` (already int8
   ONNX, so no re-export is needed).
4. Writes `models_manifest.json` (size, SHA-256, opset, op list and counts, IO names).

**The output is byte-reproducible.** Two exports to different directories give
identical SHA-256 values.

## Artifacts (for K1's manifest)

| file | bytes | SHA-256 |
|---|---|---|
| `yamnet.onnx` | 16052327 | `399b8ed4d022f0f92889573512aaab296ce53713943dfeab4651e710fea6e245` |
| `drone_head.onnx` | 139214 | `efafe63e237b89d63041fdfa7b25fe5616cccf10f38f4e229bd461c064e73664` |
| `drone_head.metadata.json` | 1912 | `271baeccaea2c46a89aaada766c4b2de97c4b272466249c09d075b6b1cff0950` |

Licences:
- YAMNet: Apache-2.0 (`minimappr/assets/yamnet/LICENSE`).
- Drone head: trained on HF `geronimobasso/drone-audio-detection-samples`. That dataset's licence is not recorded in the repo, so check it before distributing (plan Risks).

## Model contract (phone side)

**YAMNet** (`yamnet.onnx`, opset 17, IR 8):
- Input `waveform`: float32 `[samples]`, 16 kHz mono, in [-1, 1]. Any length is accepted. Inputs shorter than 0.975 s are zero-padded in-graph to one patch, matching the SavedModel.
- Outputs:
  - `scores [N,521]`: sigmoid scores, one row per 0.96 s patch at a 0.48 s hop.
  - `embeddings [N,1024]`
  - `log_mel_spectrogram [M,64]`
- Server clip score: the mean of `scores` over the patches, then argmax (`YAMNetClassifier.classify`).
- Ops: `Add Cast Ceil Concat Conv Div Gather GlobalAveragePool Log MatMul Max Mul Pad Pow Range Relu Reshape Shape Sigmoid Slice Split Sqrt Squeeze Sub Transpose Unsqueeze`. All are default-domain ONNX ops; no custom, contrib or ML-domain ops.
- Speed: a 3 s window takes about 58 ms on 1 thread (Apple M2 CPU, Python ORT 1.24). Expect several times that on the A03s.

**Preprocessing applied outside the model** (the phone applies these from the shared chain config; they are the server's `prepare_waveform_for_yamnet`, version `yamnet-prep-v2`, fingerprint `41b47e2ec7a2b4f9`):
1. Resample to 16 kHz. The server uses `scipy.signal.resample_poly(up=16000, down=sr)`.
2. Subtract the mean.
3. Apply a bounded RMS gain, boost only. The gain is the smallest of:
   - `max_gain = 64.0`
   - `target_rms / rms`, with `target_rms = 0.10`
   - `0.98 / peak`

   Then floor the gain at `min(1, 0.98 / peak)`. `rms` and `peak` are measured after centring, each with a `1e-12` epsilon.

**Drone head** (`drone_head.onnx`, opset 13, IR 7, int8 QDQ: `QuantizeLinear DequantizeLinear Gemm Softmax`):
- Input `embedding [N,1024]`. The batch dimension is dynamic; the server feeds one frame at a time.
- Output `Identity:0 [N,3]`: softmax over the labels `ambient, drone, coyote`. `ambient` is the negative class.
- Clip decision: the frame-fraction vote in `DroneHeadClassifier.classify_embedding` (M1 ports it).

## Parity results and tolerances

`tests/test_yamnet_onnx_export_parity.py` exports once per module and compares the TF SavedModel (CPU) with ORT CPU. Every waveform is first conditioned exactly as the server does it.

Clips:
- the 10 committed `tests/fixtures/field_audio` clips;
- a seeded synthetic quadrotor clip, which lands a borderline `drone` decision (clip mean about 0.69);
- three edge lengths: 15600, 16000 and 24321 samples.

| quantity | tolerance (abs) | observed max abs |
|---|---|---|
| scores | 1e-4 | 8.8e-6 (committed), 2.5e-5 (with real drone set) |
| embeddings | 2e-4 | 2.9e-5 / 4.5e-5 |
| log-mel (natural log) | 2e-3 | 4.3e-4 / 7.4e-4 |
| drone-head clip confidence | 1e-3 | well under 1e-4 |

- The top-1 YAMNet class is identical on every clip.
- Drone-head labels are identical on every clip.
- Optional run with `MINIMAPPR_DRONE_PARITY_WAV_DIR=<drone_dataset/wav>` (12 clips per class from the local training set: 12 ambient, 12 drone, 8 coyote): identical decisions, giving 12 drone, 8 coyote and 22 unknown across all 42 clips.
- The test skips cleanly without tensorflow, tf2onnx, onnx or onnxruntime (module-level `importorskip`), or when the SavedModel asset is incomplete.

Tests run:
- `tests/test_yamnet_onnx_export_parity.py`: 9 passed, about 33 s. Also 9 passed with the real-drone env var set.
- Full suite (`tests/ --ignore=tests/test_soak_harness.py`): see the final report.

## Deviations / notes

- The `.onnx` files are **not committed**. They are written to the gitignored `field-app/build/models/`. The repo does commit the 17 MB SavedModel and `drone_head.onnx`, so committing the 16 MB export would also be consistent. That is an integration decision, and the asset path is not M2-owned.
- The bundled drone head's metadata says it was trained with `yamnet-prep-v1` (max gain 32, fingerprint `1a9b0fade7b0a19b`). The server runtime now uses `yamnet-prep-v2` (max gain 64). This mismatch is pre-existing: the server only enforces it when `expected_preprocessing_fingerprint` is passed. The phone should use the same gain as the server (v2, 64) so the phone and server agree. This is flagged for M1/I2; a retrain is out of scope.
- The ORT "mobile usability" checker (`onnxruntime.tools.check_onnx_model_mobile_usability`) is about NNAPI/CoreML partitioning, not CPU-EP op coverage. It crashes on tf2onnx's perm-less `Transpose`. The Android AAR is a full build with the same CPU kernels, so a clean CPU-EP load is the relevant check.
- For reference only (not needed after GO), the in-graph front end is YAMNet's `params.py` pipeline:
  - 16 kHz input;
  - 25 ms periodic-Hann window (400 samples) with a 10 ms hop (160 samples), FFT size 512, magnitude spectrum;
  - 64 mel bins from 125 to 7500 Hz (HTK mel);
  - `log(mel + 0.001)`;
  - patches of 96 frames at a 48-frame hop.

## Needed from other phases / integration

- **U1 / K1 (androidApp assets)**: copy `field-app/build/models/{yamnet.onnx, drone_head.onnx, drone_head.metadata.json}` into `field-app/androidApp/src/main/assets/models/`. Use a Gradle copy task that runs the script, or commit the files; that choice is the owner's. Keep `noCompress("onnx")`. Pin the SHA-256 and size values above in the bundled manifest.
- **I2 (chain runtime)**: feed `waveform` with the 16 kHz conditioned window (R2) after the gain above. Run the drone head on the `embeddings` rows, and apply the M1 frame vote.
