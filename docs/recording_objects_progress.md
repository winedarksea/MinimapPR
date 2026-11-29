# Recording objects + speech foundation: progress notes

Integration branch `recording-objects-and-speech-foundation`, cut from `a3324ed`
(not from moving `main`). Not merged to `main`; the owner merges after the
concurrent bird-chorus/long-range/drones workstream lands.

Companion docs: `docs/recording_objects_contracts.md` (every contract, key,
table, module, and the hot-file change log for the merge),
`docs/recording_objects_acceptance_report.md` (acceptance 1-6 with numbers,
scoreboard, speech numbers), `docs/recording_objects_wave0_probes.md`.
Follow-ups live in `TODO.md` under "Recording objects + speech foundation (2026-11)".

## Wave log
- **Wave 0** (orchestrator): branch, sim rebuild, probes A-F (all pass;
  see probes doc), CC0/PD room clips in `tests/fixtures/room_audio/`,
  optional `ear` extra (must be installed `--no-deps`; numpy pin).
- **Wave 1a**: C1-C3 contracts (recording config/session columns/routes
  router/object_render types; trajectory tables + recorder seam; speech
  columns/keys/contracts/factory), M1 sim `--stems`, M2 shoebox room library,
  M3 SI-SDR/SIR/SAR, M4 signed direction + trajectory scoring, R2 AmbiX
  convention + A-to-B order/sign/SN3D fix (Python + Rust; it was 180 deg off),
  R3 Rust MVDR repair, R7 ADM BWF writer. Reviewed per track.
- **Wave 1b**: R1 split of `core/iamf_pipeline.py` into `recording_render/`,
  R4 LCMV extractor + mic-domain residual, R5 listener-frame trajectories,
  R6 RF64 raw store, M5 separation scenes/scoreboard/ratchet, S1 Silero VAD
  scanner, S2 STT engine interface, S3 utterance pipeline (legacy
  `speech_capture.py` deleted), S4 transcript API/relay/orphan sweep.
  Integrator wired S1/S2/S3, LCMV scoreboard rows, AmbiX soundscape.
- **Wave 2**: R8 single-node object render (MVDRBeamformer, `mvdr` type,
  one-slot selector removed), R9 third-order mixdown + 16-ch IAMF/AmbiX,
  R10 write-through capture + config cap + auto-stop, R11 nearest-node +
  alignment, R12 manifest/downloads/rerender seam, M6 room wired into sim
  (diffuse-coherent tail), M7 offline multi-source localizer, M8 trajectory
  recorder, M9 per-category gate floor, M10 neural spike (NO-GO), S5 track
  attribution/beam extractors/conversations.
- **Wave 3**: R13 full pipeline (offline localizer, ADM, 3OA, manifest, raw
  store, multi-node, per-export isolation, chunked extraction), R14 frontend
  object list + downloads, S6 speech qualification, R16 Rust extractor port
  (bit-identical parity; `object_render_backend=rust_sidecar`), M7b alias
  rejection + track stitching, R15/M11 qualification suite, export scoring,
  re-render CLI, 30-minute session, acceptance report.

## Process deviations
- Reviews ran on the merged staging branch in parallel with the next wave
  (fixes merged at the following wave boundary) rather than strictly before
  each merge, to keep the shared machine busy without idle waits.
- Package agents ran targeted tests; the orchestrator ran the full suites at
  each wave boundary (full suite takes 15-30 min on the loaded machine).
