# Recording objects: single-node acceptance report (R15, 2026-11-29)

Simulation only (plan). Scenes: M5/M6 catalog rendered by `minimappr-sim render-bundle --stems`
from the real clips in `tests/fixtures/field_audio` (one Sirith tetra, open air with a 0.4 ground
reflection; plus the RT60 0.5 s shoebox room). Every number below is measured end to end by
`tests/qualification/`: the scene is replayed frame by frame (960-sample GPS-stamped packets) into
the live `MultiSensorBuffer` of a capture manager built by `runtime_bootstrap._build_capture_manager`
(real SQLite, raw-store write-through, R13 pipeline with the default offline-localizer trajectory
source), stopped, rendered, and every format is downloaded through the recording routes. Ground-truth
rows re-render the same stored raw audio with injected true trajectories. Scoring:
`minimappr/sim/separation/recording_export_scoring.py`.

Run: `MINIMAPPR_SIM_BINARY=... pytest tests/qualification` (default: 25 tests, ~20 s; the 30-minute
session adds `MINIMAPPR_QUALIFICATION_LONG_SESSION_SECONDS=1800`).

## Acceptance 1-6

| # | Criterion (frozen threshold) | Measured | Result |
|---|---|---|---|
| 1 | Two birds 30 deg apart, 2-8 kHz, open air: SIR >= 20, SI-SDR >= 10, SIR >= 15 dB over delay-and-sum | Offline trajectories: robin SIR 58.3 / SI-SDR 24.5, tanager 55.1 / 26.7 dB. Ground truth: 59.5 / 33.2 and 53.9 / 33.4 dB. Delay-and-sum SIR 2.7 / 5.6 dB (gain >= 49 dB). No spurious objects. | PASS |
| 1 | Reverberant room (60 deg, RT60 0.5 s): SIR >= 10 | Ground truth: 23.0 / 15.2 dB. Offline: 24.6 / **5.0 dB**, one spurious object, robin bearing 15 deg off (M7b: reverberant single-tetra localization). | PASS (truth) / XFAIL (offline) |
| 2 | Lone bird stem within +-1 dB, 1-10 kHz (1/3 octave) | Tanager, offline trajectory: worst band -0.77 dB (8 kHz). Robin (bands with >= 10 dB SNR, 2-4 kHz): worst -0.49 dB. | PASS |
| 3 | Bed energy in the bird band drops >= 10 dB; zero objects leave the bed unchanged | Drop 24.4 dB (tanager), 23.7 dB (robin). Zero objects: max deviation from the plain A-to-B of the stored capture 0.0 (24-bit). | PASS |
| 4 | Bed and object bearings within 5 deg signed, incl. a rotated node | Order-3 objects / first-order bed (<= 3 kHz) from the downloaded 3OA, solo windows. Unrotated 30 deg scene, offline: objects az +0.73 / -0.59, el -1.86 / +1.14; bed az +0.27 / -0.29, el -2.55 / -0.58. Node yawed 40 deg (60 deg scene), offline: objects az 0.00 / +0.22, el -0.16 / +0.14; bed az 0.00 / +0.04, el -2.25 / -0.81. Ground truth: all az within 0.08, el within 2.25. Zero-object bed on the yawed node: az 0.00 / -0.01, el +3.2 / **-6.2** (reported, not gated: the bed then is the whole field incl. the ground image 17 deg below). | PASS |
| 5 | ADM parses and renders in the EBU renderer; IAMF and AmbiX 16-ch third order; stems + trajectories download | All 6 formats + the MP4 download (HTTP 200); stems zip has every object + residual bed; trajectories for every object; AmbiX 16 ch sample-exact; ffprobe: IAMF and MP4 `ambisonic 3`, 16 streams. ADM parses (one object per stem, 19 block pairs, block gap exactly 0 s) and renders in the EBU renderer (0+5+0) with timing warnings promoted to errors; each bird's solo window lands loudest in its expected speaker: unrotated 30 deg scene robin M+000 99.6%, tanager M+030 99.5%; node yawed 40 deg (60 deg scene) robin M-030 96.1%, tanager M+030 72.1% (gate: loudest + share >= 50%). Fixed after Finding 1. | PASS |
| 6 | 30-minute session renders without truncation; re-render from stored raw works | 1800 s, 3 perched birds (real clips), 18 lost packets: every export (3OA, ADM, residual bed, 7 stems) exactly 86,400,000 frames; render read the raw store; uncovered samples 17,280 = 18 x 960 (holes, no splices); CLI re-render from the raw store completed, same 7 objects. **7 objects for 3 birds** (offline over-segmentation; was ~98 before M7b). | PASS (no truncation, re-render) / XFAIL (one object per bird) |

Thresholds frozen at the plan values above (first scoreboard run + probe C): they hold with large
margin in open air, and probe C showed the mismatch case still clears SIR >= 20 dB when the
interferer is in the target-silent covariance (median null 37-50 dB at 2-8 kHz, 30 deg). The R4
unit gates also stay as frozen: null >= 40 dB at 2/4/6/8 kHz, distortionless within 0.1 dB,
synthetic two-source SIR >= 30 dB; mismatch row reported, not gated.

## 30-minute simulated session

Run once on 2026-11-29 (`MINIMAPPR_QUALIFICATION_LONG_SESSION_SECONDS=1800`, loaded shared laptop).

| Measure | Value |
|---|---|
| Harness feed (frames into the live buffer, faster than real time) | 224 s |
| Render after stop (offline localizer + extraction + all exports) | 727 s, RTF 0.40 |
| CLI re-render from raw (`stems,trajectories`) | 469 s, RTF 0.26 |
| Offline localizer | 1536 detections / 1440 spans, 7 confirmed + 3 rejected tracks, CPU RTF 0.035 |
| Peak RSS: test process / re-render CLI | 6.6 GB / 6.9 GB |
| Disk: raw store / session work dir (exports) / re-render | 0.71 GB / 9.65 GB / 2.25 GB |
| Lowest free disk during the run | 55.2 GB (guard: abort below 10 GB); scratch deleted after |

Peak memory is not bounded the way the memmapped input/bed suggests (6.6 GB for 30 min, ~1.3 GB at
2 min): worth profiling before multi-hour field sessions (follow-up). Wave 3 review found one cause: the time-chunked
extractor kept every chunk's stem in RAM (~2.4 GB for 7 sources x 30 min); removed, not yet re-measured. Exports are dominated by the
16-channel 3OA, the ADM and seven full-length stems.

## Findings

1. **ADM block boundaries were not decimal-exact (R7 writer) - FIXED.** ADM AXML stores times as decimals.
   Offline trajectories start blocks at arbitrary frames; k/48000 terminates only when k % 3 == 0,
   so `ear` truncated the time, the next block's `rtime` landed 1e-28 s before the previous block's
   end, and the EBU renderer refused the file. `export/adm_bwf_writer.quantize_trajectory_to_contiguous_blocks`
   now snaps interior block starts to multiples of `decimal_exact_frame_step(sample_rate_hz)` (the sample
   rate with its factors of 2 and 5 removed: 3 frames at 48 kHz, 441 at 44.1 kHz), ends = next start,
   empty blocks dropped; the strict render test is no longer xfail (row 5).
2. **Masked onsets cost SI-SDR, not SIR.** On the 60 deg scene the tanager starts while the robin
   sings; the offline localizer opens its activity at 1.79 s instead of 1.23 s, so the stem misses
   the onset: SI-SDR 3.1 dB offline vs 33.6 dB with truth (SIR 71.5 dB). Existing M7 follow-up.
3. **Lost packets under the in-memory mirror - FIXED (reporting).** Sessions shorter than the 300 s bound
   render from the capture mirror. The mirror already placed frames by sample index (a lost packet was
   zeros at its own position, not a splice), but the render replaced its coverage with all-True, so
   `uncovered_sample_count` read 0, the offline localizer could not reject gap-edge onsets, and gap edges
   were hard cuts. The mirror now hands over its coverage and the render applies the raw store's 5 ms
   gap fades; `tests/test_capture_buffer_lost_packet_coverage.py` checks the hole is counted and the
   in-memory audio equals the raw-store read sample for sample (outside the recording's end fades).

## Separation scoreboard (final run, 2-8 kHz, `scripts/run_separation_scoreboard.py`, ratchet PASSED)

Ground-truth directions **and ground-truth activity intervals** (oracle activity drives the
target-silent covariance, the post-filter and the output gate); SIR / SI-SDR in dB.

Independent review caveats (2026-11-29), not yet reflected in the gated numbers:

- Oracle activity flatters these rows. Re-run with whole-clip activity: 30 deg robin SIR / SI-SDR
  58.5 / 33.3 -> 36.6 / 25.1, tanager 53.7 / 33.3 -> 40.0 / 27.6; three-birds robin
  58.8 / 29.0 -> 22.4 / 17.4. The offline-trajectory qualification rows above use real localizer
  activity and are not affected.
- SIR uses a gain-only (0-tap) BSS projection. A beamformer's leakage is a filtered mix of the
  interferer's capsule images, so most of it is booked as artifact (SAR) instead of interference.
  On synthetic stems true SIR 20 / 40 / 60 dB reads 38.9 / 58.9 / 78.9 gain-only and exactly
  20 / 40 / 60 with 512 taps (BSS Eval v3). With 512 taps: 30 deg 53.7 / 48.8, three birds
  39.9 / 35.6 / 32.1. SI-SDR and SDR are unaffected. The "gain over delay-and-sum" figures are
  inflated by the same amount.

| Scene | LCMV extractor SIR / SI-SDR | Delay-and-sum SIR |
|---|---|---|
| two birds 15 deg (reported, not gated) | 58.4 / 27.6, 54.5 / 27.4 | -1.0, 2.8 |
| two birds 30 deg | 58.5 / 33.3, 53.7 / 33.3 | 2.7, 5.6 |
| two birds 60 deg | 59.1 / 32.4, 53.6 / 33.6 | 13.8, 29.8 |
| two birds 120 deg | 60.6 / 29.9, 57.9 / 33.1 | 15.2, 17.2 |
| three birds | 58.8 / 29.0, 43.4 / 28.6, 43.1 / 29.1 | 7.8, 14.8, 10.2 |
| same species pair | 57.6 / 36.0, 58.6 / 35.3 | 10.5, 13.5 |
| bird + diffuse ambient | 29.2 / 16.4 | 22.8 |
| moving + perched | 44.6 / 24.2, 55.8 / 33.8 | 7.6, 15.6 |
| two birds 60 deg, reverberant room | 23.0 / -0.7, 15.2 / -0.6 | 3.7, 3.6 |

Reverberant SI-SDR is a dereverberation score (the reference image includes the room); only SIR is gated.

## Speech qualification (S6, `tests/data/speech_sim_scenario_results.json`, Moonshine base)

| Scene | VAD coverage of speech time | Attribution accuracy | WER by extraction (clearest / DAS / LCMV), track_position tier | Dry-clip WER |
|---|---|---|---|---|
| two talkers, room | 98.7% (a 98.4%, b 99.6%) | 1.0 | a 0.65 / 0.70 / 0.87; b 1.07 / 1.00 / 1.00 | a 0.04, b 0.20 |
| talker + piano, room | 96.5% | 1.0 | 0.43 / 0.35 / 0.17 | 0.04 |

Attribution accuracy is oracle-driven: `GroundTruthTrackActivitySource` injects the true voiced
spans and positions as the tracks, and the scorer checks against the same spans (3 attributions
in the two-talker scene, 1 in talker + piano), so 1.0 is close to guaranteed.

Coverage gate (>= 90%) passes. Overlapping-talker WER stays high because each row transcribes the
whole utterance clip (follow-up: trim per-row extraction to the track's activity).

## Wave 0 probes (WAVE0_PROBES.md)

- A. EBU `ear` 2.1.0: PASS, installed `--no-deps` (optional extra, lazily imported).
- B. Third-order IAMF via ffmpeg 9.0.2: PASS (16-stream `ambisonic 3`; MP4 needs explicit stream groups; object elements rejected, so objects are encoded into the scene).
- C. LCMV under capsule mismatch: nominal nulls exact; mismatch median 37-50 dB with the interferer in the covariance, 17-21 dB explicit null only; drove the default loading 1e-3 and the leak-robust 3e-2.
- D. Offline onset localizer: RTF 0.063; one peak per frame + cross-span persistence (M7); grid not the bottleneck.
- E. `_extract_audio` under Rust ingest: works in the combined role (sidecar republishes raw frames); api role has no buffer.
- F. CC0 / public-domain room clips committed (`tests/fixtures/room_audio`).

## Neural separation spike (M10): NO-GO

Go needed >= 3 dB median gain over the beamformer on two thirds of the scenes, none > 1 dB worse,
ONNX export working. Best case (bird MixIT 8 after LCMV): 0/8 bird scenes gain, median of scene
medians -4.6 dB, worst -14.0 dB; MixIT 4 and Conv-TasNet (speech, 0/2) also lose. ONNX export works
(fixed length only).

## Live tests to request

- Two loudspeakers at known bearings, alternating, to measure real SIR.
- Tilted and rotated node pose; capsule gain/phase mismatch.
- Dawn-chorus listening in Reaper/EAR and an IAMF player.
- A 30-minute recording with real packet loss; wind.
- Two-node nearest-node render with GPS-PPS.
- Re-rendering a real raw capture from the Bluefin box (`scripts/rerender_recording_from_raw.py`).
- Two talkers in a real room for speech coverage and attribution.
