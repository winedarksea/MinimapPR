# Wave 0 probe outcomes (authoritative for package briefs)
Full probe write-ups lived in the session scratchpad; this file is the committed summary used by every package brief.

## A. EBU `ear` 2.1.0 — PASS (installed with --no-deps)
- Normal install would downgrade numpy 2.0.2->1.26.4 (and attrs, lxml). Installed into the env via `pip install --no-deps ear==2.1.0 ruamel.yaml multipledispatch`; numpy/scipy unchanged.
- => `ear` is an OPTIONAL extra that must be install-guarded: code imports it lazily; tests use `pytest.importorskip("ear")`. pyproject extra `ear` documents `pip install --no-deps ear==2.1.0 ruamel.yaml multipledispatch`.
- R7 uses the `ear` library (ADMBuilder.create_programme / create_content / create_item_hoa(..., normalization="SN3D") / create_item_objects(track_index, name, block_formats=[AudioBlockFormatObjects(rtime, duration, position=ObjectPolarPosition(...), jumpPosition=JumpPosition(...))]); generate_ids; adm_to_xml + lxml; populate_chna_chunk(ChnaChunk()); openBw64(path,"w",chna=...,formatInfo=FormatInfoChunk(...),axml=...).write(pcm)). HOA pack + objects in one programme works. `ear-render -s 0+5+0 in.wav out.wav` renders; object at +30 deg -> M+030 energy share 1.000.
- Gotchas: write polar distance 1.0 (distance < 1 widens the source); set jumpPosition deliberately (else interpolation across the block).

## B. Third-order IAMF via ffmpeg 9.0.2 — PASS
- 16 mono streams, scene element `layer=ch_layout=ambisonic 3:ambisonics_mode=mono`, ACN order 0..15; flac/pcm/opus work (aac fails). Exact commands in probe_ear_iamf/RESULTS.md (enc.sh).
- Decode: ffmpeg exposes 16 substreams; amerge in stream order recovers ACN order and signs (corr >= 0.958 opus, 1.0 flac). Plane wave az40/el20 direction error 0.00 deg.
- MP4: bare `-c copy -f mp4` silently drops IAMF grouping -> R9 acceptance must ffprobe the MP4 for `ambisonic 3`. Needs explicit `-stream_group map=` + unique non-zero `-streamid`.
- IAMF object elements rejected (only channel/scene) -> objects are encoded into the 3rd-order scene, as planned.

## C. LCMV null depth under capsule mismatch (tetra 5 cm, 48 kHz)
- Nominal = true manifold: nulls numerically exact; broadband SIR 65-70 dB, 0.00 dB distortion. R4 sim gates hold: null >= 40 dB @2/4/6/8 kHz, distortionless 0.1 dB, two-source SIR >= 30 dB.
- Mismatch (±1 dB, ±5 deg phase, ±2 mm, look error <= 5 deg), interferer present in target-silent R: null median 37/43/46/50 dB (30 deg sep) p10 29/33/37/40; distortion ~0.4 dB median, p90 ~1 dB.
- Explicit null only (interferer absent from R): ~17-21 dB under mismatch.
- Target leakage into R causes cancellation at low loading: default loading 1e-3..1e-2 (trace-relative); add a leak test; leak-robust mode 1e-2..1e-1.
- R4: keep nominal gates; ADD a reported, non-gating mismatch row (optionally gate: INR 30 dB, >= 30 deg sep: null median >= 35, p10 >= 25 dB at 4-8 kHz; p10 >= 20 dB at 2 kHz; SIR p10 >= 25 dB; distortionless within 1 dB).
- Acceptance #1 (SIR >= 20, SI-SDR >= 10, >= 15 dB over DAS) reachable in sim even with mismatch, IF scenes pin: >= 30 deg separation, per-mic SNR >= 20 dB, interferer active in target-silent frames. SI-SDR is noise-limited (diffuse -10 dB -> SI-SDR 9.3 dB).

## D. Offline onset localizer (`localize_onset_clusters`)
- Timing 48 kHz 4 ch 1.5 s spans: 95 ms mean / 157 p95 per span (RTF 0.063; 30 min -> ~114 s). ~60% in LM bearing refinement.
- Default settings on onset_single_tetra_overlap: robin tracked only 1/20 spans (duplicate clusters from 3 peaks/frame within one broad lobe + cluster_max_count=4 drop; single-span persistence), tanager 20/20 median 2.1 deg.
- With 1 peak per frame + persistence 1: both 20/20; robin median 9.0 deg (el -9 deg from ground reflection on a sustained 2 kHz sweep), tanager 2.1 deg; without ground reflection 0.7 / 1.0 deg.
- Grid is NOT the bottleneck (LM refinement makes direction continuous); no 3.3 kHz cap on this path.
- => M7: one peak per frame (or suppression angle > elevation step), persistence counted across spans via cross-span linking, no grid work. Gate median <= 5 deg on azimuth and broadband sources; elevation for sustained narrowband calls over reflective ground reported (follow-up: ground-image term).

## E. `_extract_audio` under Rust ingest
- Combined process role + Rust ingest: works. Sidecar publishes `raw_audio_frame` SSE for every decoded frame (all channels, full rate, PCM16, packet timestamps); `IngestStreamConsumer._handle_raw_audio_frame` appends into the live `MultiSensorBuffer` (32 s rolling) which mirrors into active `ChunkedCaptureSessionBuffer`s. Recording path never reaches the range-lease branch.
- api role: no buffer -> 503 (out of scope; R10/S1 state "combined role required").
- Under Rust, `sequence` is None (sidecar omits it). Dropped frames appear as coverage holes, not splices.
- R10: write-through must not block `ChunkedCaptureSessionBuffer.append` (inline on ingest path): queue/thread writer. Optionally make the unreachable range-lease branch fail loudly.
- S1: poll `MultiSensorBuffer.get_recent_window_for_sensors` / `get_synchronized_window` from its own periodic task; do NOT hook append.

## F. Room clips (CC0 / public domain), 48 kHz mono 16-bit, ~3 MB, committed at tests/fixtures/room_audio/
- talker_a_coleman_i_died_for_beauty.wav (female, 9.1 s, LibriVox PD) transcript: "I died for beauty, but was scarce adjusted in the tomb, when one who died for truth was lain in an adjoining room."
- talker_b_hynes_daffodils.wav (male, 14.1 s, LibriVox PD): "I wandered lonely as a cloud that floats on high o'er vales and hills, when all at once I saw a crowd, a host, of golden daffodils;"
- music_goldberg_aria_katz.wav (piano, 8.0 s, Musopen CC0)
- manifest.toml + ATTRIBUTION alongside.
