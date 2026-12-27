# Localization and extraction: reviewed research findings

2026-12-26. Covers finding a sound's position, extracting audio from that position for the classifiers and the immersive
recording, and synthetic tests that predict field performance.

**How it was made.** Five literature searches, each checked by a separate reviewer who read the papers and tested the main
claims on our own code. The results that carry a recommendation were then compared with the raw outputs, and the bearing
methods were re-run on real recorded noise. No production code was changed.

**How to read the numbers.** Each result is marked by the evidence behind it:

- **[real]**: real recordings of real sources
- **[real noise]**: simulated calls added to our eight four-channel outdoor recordings (one node, one site, 2026-12-08)
- **[sim]**: fully simulated

A ratio below 1 means less error than today. Brackets are 95 % intervals. "p90" is the error that 90 % of cases stay under.

## 1. Summary

1. **Our simulated noise gives the wrong answer about which algorithm is better.** The reviewers' best bearing method cut
   the median error to 0.24 of today's in simulated noise. On real recorded noise it gave 0.98: no gain. The same code ran
   on the same calls. Fix the test noise before tuning any more bearing algorithms (section 2).
2. **The best-supported bearing change is simple.** Weight each frequency by how far the call stands above the noise just
   before it, then combine several windows over 250 ms. Ratio 0.44 [0.33, 0.65] **[real noise]**. It does little for faint
   calls.
3. **The best-supported network change is to keep four correlation peaks per microphone pair, not one**, and search for the
   position they agree on. Over 161 live gunshot tests the median error fell from 21.9 to 8.4 m **[real]**. It needs five or
   more nodes in earshot.
4. **The object extractor cancels its own target when the onset is found late.** Two reviewers found this separately. One
   existing setting largely fixes it **[sim]**.
5. **Published gains shrink outdoors.** In the clearest case, a beamformer that halved speech recognition errors on simulated
   data made them worse on the real test set.

### What to do first

| Order | Change | Evidence | Effort |
|---|---|---|---|
| 1 | Real-noise injection test (T1) and a corrected noise model (T2) | real noise | small |
| 2 | Longer target guard in the object extractor (I1) | sim, two separate checks | very small |
| 3 | Signal-to-noise weight in the same-node bearing (I2, step 1) | real noise | small |
| 4 | Gunshot recordings as a regression test (T3) | real | small |
| 5 | Runaway guard on every fix (I4, already in `TODO.md`) | our earlier measurements | small |
| 6 | Four peaks per pair (I3) | real, impulses only | medium to large |
| 7 | Wind and sound speed in the stated region (I5) | sim | medium |
| 8 | One day with a loudspeaker at surveyed points (section 7) | - | a field day |

## 2. The main finding: our test noise is wrong

We have two noise models, and they fail in opposite ways. This is the coherence between the three healthy microphones
(1 = identical sound, 0 = unrelated):

| Band | Real, quiet parts | `tests/outdoor_scene_sounds.py`, "road" | Layer 1 simulator |
|---|---|---|---|
| 100-300 Hz | **0.94** | 0.99 | 0 by design |
| 300-700 Hz | **0.83** | 0.97 | 0 by design |
| 700-1500 Hz | **0.51** | 0.91 | 0 by design |
| 1.5-3 kHz | **0.12** | 0.72 | 0 by design |
| 3-6 kHz | **0.08** | 0.62 | 0 by design |

- Real background is shared between microphones at low frequencies and mostly unrelated above about 1.5 kHz.
- The road model measured coherence from 100 to 600 Hz only and assumed that it continued upwards. It does not.
- Layer 1 noise is independent at every frequency. That is about right above 1.5 kHz and wrong below 700 Hz, where owls,
  howls, traffic and speech are.
- During loud moments the real coherence at 1.5-3 kHz rises to 0.4-0.8, so passing sources matter too.

**What it does to results** (648 calls per row, one tetra, median bearing error against today's front end):

| Method | Simulated noise | Real noise | Real noise, other channel reading* |
|---|---|---|---|
| Noise whitening with a switch (the reviewers' first choice) | **0.24** [0.18, 0.33] | **0.98** [0.66, 1.48] | **1.13** [0.85, 1.50] |
| Plain noise whitening | 0.22 [0.16, 0.30] | 0.82 [0.56, 1.26] | 0.83 [0.60, 1.00] |
| Subtract the noise cross-spectrum, with signal-to-noise weight | 0.36 [0.29, 0.46] | 0.73 [0.54, 1.09] | 0.87 [0.66, 1.13] |

\* The node's channel order was corrected the day before these recordings. If it had not been reflashed, the weak channel is
the top microphone and not a base one. Bearing results that depend on this were run both ways.

**Limits.** Eight recordings from one node at one site, about 220 s in total, with one weak microphone. The calls and their
echoes are simulated. This proves that our noise models mislead; it does not describe every site.

## 3. Synthetic tests

Each test names a variant that it must catch. A test that passes the broken variant is not measuring anything.

### T1. Simulated calls in real recorded noise (build first)

- **Recipe.** Pick a random four-channel stretch: 1 s of history, a 50 ms gap, then the event window. Add a call from a known
  direction by exact delays. Give the call random capsule errors: gain 1 dB, phase 5 degrees, position 1 mm (standard
  deviations). Give the call each channel's real sensitivity for shared sound; the plain level misleads, because a weak
  channel can have loud noise of its own. Set the level in the call's own band, -6 to 30 dB. Do not touch the history.
- **Score.** Median and p90 by source type and by call level. Resample whole recordings for the intervals, not single calls.
- **Must catch.** Noise whitening with the switch: 0.24 in simulated noise, about 1.0 here.
- **Limits.** Valid for the site, weather and node that made the recordings. More sites matter more than more calls. Keep the
  recordings out of the public repository unless you clear them.
- **Extra background.** [DEMAND](https://zenodo.org/records/1227121) has outdoor scenes recorded with 5 cm microphone spacing.
  Its licence is stated in two ways (CC BY and CC BY-SA), so treat it as share-alike.

### T2. A noise model that matches the recordings

- **Change.** Mix shared and independent noise by frequency, in both `tests/outdoor_scene_sounds.py` and `AmbientNoiseConfig`
  in `minimappr-sim/src/scenario/mod.rs`. Starting values, derived from the table above, for independent noise relative to
  shared noise: -13 dB at 100-300 Hz, -8 dB at 300-700 Hz, -1 dB at 700-1500 Hz, +8 dB above 1.5 kHz.
- **Then add** single passing sources whose level and direction change within a second. Every noise method in this review was
  flattered by steady noise.
- **Accept if** the coherence is within 0.1 of the recordings in each band, and the three ratios in section 2 land inside
  their real-noise intervals. Tune on four recordings and check on the other four.

### T3. Real multi-node recordings with known positions

| Data | Contents | Use |
|---|---|---|
| [ShotSpotter live-fire tests](https://github.com/ShotSpotter/research.accuracy-of-gunshot-location) (CC BY 4.0, 43 MB) | 162 tests, 9 firing positions, 4-6 sensors over 0.3-1.6 km, audio and surveyed positions | Cross-node timing, wrong peaks, node dropout |
| [Loudspeaker grid](https://zenodo.org/records/18500091) (CC BY 4.0, 6.75 GB) | 9 single-microphone recorders at 50 m, 701 timed animal playbacks | Simulate the same site and compare: this measures our own gap between simulation and reality |

- **Baseline to reproduce on the gunshots:** 52 % within 25 m, median 21.9 m, with one peak per pair and no refit.
- **Must catch.** On the loudspeaker grid, assuming 343 m/s when the data fits about 334 m/s. Correcting this alone took the
  median error from 1.62 to 1.21 m **[real]**.
- **Trap.** Score against the speaker that played, never the nearest one. Nearest-speaker scoring gave a p90 of 1.8 m where
  the true value was 36 m.
- **Limits.** Neither set has a compact array, so they say nothing about single-node bearings.

### T4. An echo at some nodes only

- **Recipe.** At one or two of five nodes, lower the direct sound by 6 or 12 dB, or block it, and add an echo 5-60 ms later at
  0.7 with random sign. Leave the other nodes clean. Today our scenes give every node the same reflectors.
- **Score.** The share of fixes within max(5 m, 10 % of the site), and the share of pairs whose true delay is the first peak or
  among the first four.
- **Must catch.** One peak per pair: 14 % hits with two bad nodes, against 42 % with four peaks **[sim]**.
- **Realism check.** On the real gunshots the true delay is the first peak in 40 % of pairs and among the first four in 60 %.

### T5. Does the stated region hold the truth?

- **Recipe.** Turn on one error at a time, then all, then none:
  - wind, 3 m/s per axis
  - sound speed, 0.5 %
  - node position, 1.5 m
  - air movement between nodes, one random delay per node and call. By day the difference between two nodes 10 m apart has a
    standard deviation of 0.11 ms at 30 m, 0.32 ms at 300 m and 0.59 ms at 1 km. Divide by the square root of 2 per node.
- **Score.** The 95 % region holds the truth in 90-98 % of at least 200 good fixes per row.
- **Must catch.** Today's region at 1 km with all errors on: 65 % with five points, 33 % with three tetras **[sim]**.
- **Limits.** The delay sizes are calculated and uncertain by about a factor of two. Repeated real playbacks at 50-60 m varied
  by 0.3-0.7 ms, which agrees, but that includes recorder clock wander.

### T6. Object extraction with wrong inputs

- **Why.** Our separation scoreboard gives the extractor the true bearing, true activity times and ideal capsules. The CHiME-3
  speech challenge made the same kind of mistake (section 6).
- **Recipe.** Bearing off by 5, 10 and 15 degrees. Activity times 0-1 s short. Capsule errors as in T1. Reflections at 10, 5 and
  0 dB below the direct sound.
- **Score.** The level of the target after extraction, next to delay-and-sum and one raw microphone. Do not rely on the
  suppression of other sources (SIR): it stayed at 36 dB while the target was being destroyed.
- **Must catch.** Today's 50 ms guard with activity 0.3 s short and capsule errors: quality 7.6 dB, below delay-and-sum (20.1)
  and the raw microphone (12.6) **[sim]**.
- **Trap.** The bird clips in `tests/fixtures/field_audio` begin with 0.45-1.4 s of near silence. Take the onset from the first
  loud frame, or the test shows no problem.

### T7. Classifier renders at an equal false-positive rate

- **Recipe.** Real clips in noise, including species that are absent and clips of noise only. Compare one microphone, the best of
  four, today's render and the candidate. Report recall at the score threshold that gives the same wrong-label rate for each.
- **Must catch.** The maximum over four microphones. It looks better at a fixed threshold, but wrong labels rise from 6 % to
  20 % of scenes, with no proven gain at an equal rate **[sim]**.
- **Noise.** Use T1 noise (the T2 model failed, section 9). Independent noise gives delay-and-sum a false 6 dB at 300 Hz, where the true gain is 0.1 dB.

### T8. Smaller tests we do not have

| Test | Recipe | What it catches |
|---|---|---|
| Wrong node heading | Rotate the true microphones by 0, 5, 10 and 20 degrees, not the metadata | Regions that ignore heading error |
| One microphone cutting out | Bursts of 50-500 ms, 20 dB down or silent | Checks that only look at average level |
| Inside and outside the network | Report the two separately, always | One field study: 1.9 m inside, 10.2 m outside **[real]** |
| Noise only | Ten minutes of background | A steady, confident false bearing |

### How to show that a synthetic test is realistic

1. **It ranks algorithms in the same order as real data.** This matters more than matching the error size. Include one or two
   deliberately broken variants.
2. **Its background matches** the recordings in level, coherence and direction, on recordings not used for tuning.
3. **Negative controls fail:** swapped channels, a node turned by 90 degrees, noise only, shuffled truth.
4. **Resample by source position or recording.** Forty playbacks from one spot are close to one sample.

## 4. Tips

| Tip | Value | Evidence |
|---|---|---|
| Weight each frequency by signal to noise | `max(0, 1 - noise / power)`, noise from the second before the call | real noise, 0.76 and 0.59 |
| Do not combine windows for impulses | keep one 40-80 ms window | real noise: 2.2 to 5.3 degrees |
| Leave a gap around the target when learning the noise | 0.4-1 s, not 50 ms | sim, two checks |
| Keep four peaks per pair | at least 1 ms apart | real gunshots |
| Aim for five nodes in earshot | four can detect a bad arrival, five can reject it | real gunshots |
| Set sound speed from a thermometer | 1 km network, no reading: about 6 m error inside, 80 m outside | calculated; wrong speed confirmed on real data |
| Survey node positions on small sites | 1.5 m GPS error is the largest error below 100 m; aim for 0.2 m | calculated |
| Ignore 1 us GPS clock error | 100 to 10,000 times below the other errors | calculated |
| Include source height at 30 m | assuming ground level for a bird 10 m up costs about 2 m | calculated |
| Do not trust range from nodes 10 m apart beyond about 100 m by day | air movement alone allows errors of 100 m or more at 300 m | calculated |
| Do not mix raw audio into a linear beam | recall 0.47 to 0.34 | sim |
| Do not run a generic denoiser before speech-to-text | worse in 40 of 40 cases in one study | published, synthetic noise |
| Use the level difference between nodes as a hint, never a veto | catches a quarter to a third of wrong fixes | sim |
| Give each baseline the same length of audio as the new method | - | several papers do not |

## 5. Improvements

Every item needs its acceptance test on fresh seeds before it ships. "The usual rule" is the one in
`scripts/measure_bearing_band.py`: median and p90 both improve, and no source type gets more than 10 % worse.

### I1. Protect the target from its own late onset in the object extractor. Try now.

- **Problem.** When the onset is found 0.5 s late, the missed half second counts as noise. The filter then cancels the rest of
  the song. This explains much of the 33.6 to 3.1 dB drop in `docs/recording_objects_acceptance_report.md`.
- **Change.** Raise `target_activity_guard_ms` in `minimappr/object_render/extractor_tuning.py`. The value already reaches the
  Rust extractor. Then add up to 1 s of audio before the onset where the localizer is unsure of it.
- **Evidence [sim].**

  | Check | 50 ms guard (today) | Longer guard |
  |---|---|---|
  | Onset 0.5 s late, 16 scenes, quality after the onset | 2.5 dB | 22.8 dB with 1 s |
  | Activity 0-0.6 s short, 24 scenes, worst tenth of target level | -13.9 dB | -0.8 dB with 400 ms |

- **Why it may fail.** Dense song leaves too little audio without the target. Below 32 such frames the extractor falls back to a
  weaker mode.
- **Accept if** T6 passes at 0, 0.25, 0.5 and 1 s late, on-time scenes lose less than 0.5 dB, and a scene with only 0.5 s of
  target-free audio stays within 1 dB of delay-and-sum. Sweep 200 ms to 1 s; the two checks do not agree on a best value.

### I2. Signal-to-noise weight, then pooling, for single-node bearings. Test first.

- **Change, step 1.** In the same-node correlation, weight each frequency by how far it stands above the second before the
  trigger. Files: `minimappr/core/localization.py`, `minimappr-core/src/gcc_phat.rs`,
  `minimappr-core/src/srp_phat.rs`.
- **Change, step 2.** For calls that are not impulses, add the maps of 80 ms windows over 250 ms with the same weights.
- **Evidence [real noise],** 720 calls, median angle error, both channel readings:

  | Method | Reading A | Reading B | Impulses (A) |
  |---|---|---|---|
  | Today's window | 24.2 deg | 35.3 deg | 2.2 deg |
  | Our engine, same window | 25.9 | 32.9 | 3.3 |
  | Step 1 | 18.4, ratio 0.76 [0.59, 0.90] | 20.7, ratio 0.59 [0.49, 0.76] | 2.2 |
  | Step 2 | 10.6, ratio 0.44 [0.33, 0.65] | 14.3, ratio 0.41 [0.32, 0.56] | **5.3** |

- **What it does not fix.** Faint calls: 56 to 51 degrees (A). The p90 is still above 90 degrees. Treat a faint single-node
  bearing as a weak hint.
- **Why it may fail.** Calls stood still, only one was present, and it was tested with our own grid search and not inside the
  engine. A second caller within 250 ms would be blended in. This variant was first picked from about 20, then confirmed on
  fresh seeds but on the same eight recordings.
- **Cost.** Step 1 is negligible. Step 2 is about five times the map work and up to 170 ms more delay; not timed.
- **Accept if** the usual rule holds on T1. Step 2 must also beat step 1, leave impulses alone, and not raise the error with two
  callers by more than 10 %.

### I3. Four peaks per pair and a pooled position search. Test first.

- **Change.** Keep four peaks per pair in `minimappr/core/tdoa_measurements.py` and `minimappr-core/src/gcc_phat.rs`. Search
  coarse to fine for the position that most pairs agree on, then pass the agreeing peaks to the existing Cartesian solve. The
  sidecar message carries one delay per pair today and needs four. This may also be the grid redesign that `TODO.md` asks for.
- **Evidence [real].** Gunshots, share of fixes within 25 m:

  | | One peak (today) | Outlier refit (off by default) | Four peaks, pooled |
  |---|---|---|---|
  | All 161 tests | 52 % | 57 % | **70 %** |
  | 6 sensors (58 tests) | 38 % | 67 % | **90 %** |
  | 4 sensors (99 tests) | 62 % | 53 % | 60 % |
  | Median error, all | 21.9 m | 18.3 m | **8.4 m** |

  On our own 800 simulated scenes the hit rate rose from 0.31 to 0.48 **[sim]**.
- **Note on the refit.** With four sensors it did worse than leaving it off. Consider that before turning it on.
- **Cost.** About today's solve: 94-148 ms against 86-125 ms in Python for five nodes.
- **Why it may fail.** Only nine firing positions, all loud impulses. It turns more calls into fixes, and some are wrong. Without
  echoes at 30 m the simulated median was slightly worse than with the refit (3.9 against 2.4 m). Two callers at once were not tested.
- **Accept if** recall on E8 rises by 0.05 or more, p90 grows by less than 10 % on calls fixed both times, two-caller mix-ups
  rise by less than 0.05, and at least 80 % of gunshots with five or more sensors land within 25 m.

### I4. Runaway guard on every fix. Do it.

Already in `TODO.md` and measured there: lost calls 122 to 12 of 432. Reuse `measures_no_range` from
`minimappr/core/tdoa_outlier_refit.py`. Do it before I3 and I5.

### I5. Wind and sound speed in the stated region. Test first.

- **Change.** `TODO.md` plans one sound-speed term. That is not enough; add two wind terms as well. Then test a floor of about
  0.3 ms on delays between nodes for air movement.
- **Evidence [sim].** Share of 95 % regions that hold the truth at 1 km:

  | | Today | Sound speed only | Sound speed and wind |
  |---|---|---|---|
  | 5 points | 65 % | 69 % | 99 % |
  | 3 tetras | 33 % | 57 % | 94 % |

- **Why it may fail.** The test drew wind of the same size that the term assumed, so the result is optimistic. Regions grow two to
  three times at 1 km. A 1 ms floor hurt tetra networks, because it handed the solve to poor same-node pairs.
- **Accept if** T5 passes, sites up to 100 m change by less than 2 points, and the median E8 region grows by less than 25 %.

### I6. Steer the live classifier render above 3.4 kHz. After I2.

- **Problem.** `minimappr-ingest-sidecar/BEAMFORMED_RENDER_CONTRACT.md` says that steering above the alias cutoff scrambles the spectrum. It does not harm
  the steered direction; it lets some other directions through. The plain average used there now lowers calls at 3-8 kHz by a
  median of 7.8 dB.
- **Change.** Set the upper limit from the bearing uncertainty, `0.2 * c / (aperture * sin(sigma))`, and use one microphone above
  it. This gives about 2.4 kHz at 35 degrees and 7.9 kHz at 10 degrees. The 0.2 is the reviewer's choice.
- **Evidence [sim].** BirdNET recall at an equal wrong-label rate, 128 scenes: one microphone 0.26, today 0.33, full-band steering
  0.47. The gain over today is +0.14 [+0.02, +0.26].
- **Why it may fail.** At 35 degrees of bearing error the gain is gone (+0.01), so it depends on I2 and on honest uncertainty.
- **Accept if** T7 shows +0.10 recall at the two hardest levels with 10-degree errors and no loss above 0.03 at 35 degrees.

### Smaller items

| Item | Status |
|---|---|
| Give the omni scan its own high-band setting. One setting now controls both the scan and the steered render, in `minimappr/core/omni_scanner.py` | Test first; the gain is not proven |
| Superdirective beam for 300 Hz-1 kHz calls, with loading 0.1 and not the present 0.01 | Test first; amplifies wind, needs a good bearing |
| Gentler post-filter (-6 to -8 dB, not -15) for stems sent to speech-to-text | Idea; supported for neural enhancers only |
| Widen the bearing's uncertainty by call-to-noise level, not by pair quality | Idea; strong in steady simulated noise only. Never use it to drop faint calls |
| Calibrate capsule phase | 5 degrees of phase error alone gives about 18 degrees of bearing error at 300 Hz **[sim]** |

### Check the weak microphone

In the 2026-12-08 recordings channel 2 is 15-20 dB less sensitive than the others, while its own noise is about as high. It
adds almost nothing for quiet sounds. Whether to leave it out depends on which microphone it is **[real noise]**:

- **Base microphone:** leaving it out raises the azimuth error from 15.5 to 48.5 degrees. Keep it.
- **Top microphone:** leaving it out changes little (14.3 to 15.8 degrees).

Tap each microphone to find out, and replace the bad one if you can. The "tetra, 3 mics" layout in `tests/pair_weight_scenes.py`
drops channel 2 in either reading: a base microphone by the current channel order, the top one by the old.

## 6. Baselines and claims

### Where the baseline is the lesson

- **Delay-and-sum against an adaptive beamformer (CHiME-3).** Simulated word errors fell from 21.89 to 10.99 %. On the real test
  set they rose from 32.97 to 38.18 % ([paper](https://arxiv.org/pdf/1509.06882)). The authors blame early reflections but did
  not isolate the cause.
- **Plain SRP-PHAT.** It came level with the newer GCC-MPHAT (1.22 against 1.18 m). In the LOCATA challenge, simple correlation
  with tracking did well.
- **FS-GCC.** Its large gain is simulated. On real recordings it was 2.51 to 2.39 degrees.
- **Neural localizers (SONNET, Neural-SRP).** They beat untuned baselines in one or a few rooms. No outdoor evidence and none at
  5 cm spacing.
- **One microphone against a beam for BirdNET.** The paper with "588 % more detections" kept the best of 31 beams and did not count
  false positives. The beam also won with almost no noise present, so its baseline was handicapped.
- **Our own scenes.** Two noise methods looked four to eight times better in our simulated traffic. On real noise they gained
  between nothing and a third.

### A fair target for us

| Study **[real]** | Calls localized | Error of those kept |
|---|---|---|
| [Automatic, 9 nodes, 50 m grid](https://pmc.ncbi.nlm.nih.gov/articles/PMC13376177/) | 34 % | mean 1.14 m |
| [4 nodes, 25-50 m, marked by hand](https://www.cs.mun.ca/~dwilson/download/mennill-et-al-2012%20(1).pdf) | 49 % inside the network | 1.87 m inside, 10.2 m outside |
| [20 nodes, 1 km, wolf howls](https://pmc.ncbi.nlm.nih.gov/articles/PMC5897954/) | 17 % reached four microphones | mean 167-315 m |

Our simulated 49 % recall is in the normal range. Our p90 of 57.7 m looks worse mainly because field studies discard doubtful
fixes and we publish them. **Proposed target** for sites up to 100 m with five or more nodes: publish at least 35 % of calls, with
95 % of the published fixes within 5 m, inside the network, on real playback. Downgrade doubtful fixes to a bearing or "heard";
do not drop the detection.

### Do not believe

- **"Simulation is ten times too optimistic."** This comes from one frozen lake with three microphones and five speaker positions.
  Its median was 10 times worse in reality and its p90 117 times ([paper](https://arxiv.org/abs/2608.08911)). The lesson is that
  the tail grows most.
- **"Averaging halves the error."** Unweighted averaging gave 0.79 [0.61, 1.02] and 0.95 [0.76, 1.15] on real noise. The weighting
  does much of the work.
- **Any extraction result quoted only as suppression in dB**, including our own 37-50 dB nulls.
- **"Early reflections caused the CHiME-3 gap."** Plausible, never tested.
- **Any firm limit for low calls (owls, howls) on a 5 cm array, in either direction.** The theoretical limit was about 1-3 degrees
  for medium and strong calls in our simulated road noise, but 10-31 degrees for a 300 Hz tone in independent noise. Real noise
  lies between the two. Repeat this with T2 noise.

## 7. What still needs the field

Nothing here proves performance on our own nodes with real sources. One day would settle most of it:

- Play about ten known sounds from at least 20 surveyed positions, inside and outside the network, at calm and windy times.
- Log temperature and wind. Record ten minutes of background at each node.
- Play two loudspeakers at once at known bearings, then each one alone. This is the only real check of I1 and of our null depths.
- Repeat with the bad microphone replaced.

## 8. Not verified

- The weather and survey accuracy of the loudspeaker grid. Its audio was not downloaded; only its saved delays were used.
- Any two-caller scene with I2 or I3, any reverberant room, and any moving source.
- Run time in Rust for any of these changes.
- Papers that could not be read in full, including Weiss 2026, Donohue 2007, Zhang 2008 and Le Penru (virtual acoustics). None
  supports a recommendation.
- `docs/point_network_bakeoff.md` gives a median bearing jump of 6.9 degrees between neighbouring windows for these recordings. On
  quiet stretches we measured 65 degrees. The two probably used different windows; the original selection was not found.

## 9. What was tried since (2026-12-27)

Limits were written down before each score. Nothing below was relaxed afterwards. "A" and "B" are the two channel readings:
as stored, and with channels 2 and 3 swapped. Only one is true. Evidence for "as stored": by its
sample count the node last started on 2026-12-07 at 19:23, an hour after the channel-order fix (ee5700367) and minutes before its
orientation was set, so it was probably flashed with the fix then. Not proven: a tap on each microphone would settle it.

| Item | Result | Status |
|---|---|---|
| T1, real-noise injection | Passes all 10 conditions, 648 scenes per cell. The whitening with a switch: 0.23 [0.18, 0.28] in road noise, 0.85 [0.59, 1.15] (A) and 1.21 [0.83, 1.63] (B) in real noise | `scripts/measure_noise_realism.py` |
| T2, matched noise model | Fails. Coherence at 3-6 kHz 0.09 against 0.21 on recordings not used for tuning (limit 0.1). In B, three method ratios miss their ranges, two of them narrowly | Not merged; not gate evidence |
| T2, noise option in the Rust simulator | Fails the same coherence limit on two bands. Not refitted, because that would use up the check recordings | Not merged |
| T3, gunshots | Fails as written: 49 % within 25 m, median 33.0 m; with the refit 55 % and 18.1 m | See below |
| I1, longer target guard | Worst tenth +10.3 dB [8.6, 11.9] with a late onset and 18 of 22 limits met, but 81 lines of the separation scoreboard regress, 5-9 dB worse | Not merged; default stays 50 ms |
| I4, runaway guard on every fix | Fails. Lost calls fall only to 0.53-0.64 of before (limit 0.5). 59 to 116 more bearings are over 20 degrees off, and false tracks rise from 22 to 160 | Not merged |
| I2 step 1, signal-to-noise weight | Stopped on the tuning recordings. Best form, with the phase slope weighted too: median error 0.67 [0.55, 0.94] of today's (A) and 0.69 [0.48, 0.91] (B). In A it makes impulses worse, 7.0 to 10.5 degrees | Not built; check recordings not scored |

- **T3 depends on rounding.** 99 of the 161 tests have four sensors, exactly as many as the solve needs, with none left to check it.
  About 15 of those fixes flip with rounding, and none of the 62 with more sensors. Moving the delays by 1 fs
  moves the score between 48 and 50 % and the median between 24 and 38 m. The correlation peaks are the same on both
  machines. Whether to change the pass mark is undecided; until then T3 counts as failed.
- **I2 looked better in the first small tests.** On eight tuning recordings, seeds 300-327 (756 calls per reading) gave ratios of
  0.78-0.87 for the best forms, and 0.90 and 0.99 for the form proposed here (noise from before the trigger); the intervals in B
  reached 1. Weighting the phase slope as well helped on seeds 328-351 (648 calls), but every form tried there, also with a weight
  per microphone, made impulses in A 1.3 to 1.6 times worse. The limit is 1.25,
  whether or not the loss is proven, and with 72 impulses it is not: the intervals include 1. Leaving out one recording
  at a time, the upper end was 1.04 or more in A. Several forms were compared on the same recordings, so the best figure flatters. Step 2 was not
  tried in the engine. Worth another try once the true channel order is known, or with the weight left off for impulses, on new
  recordings.
- **The limits for I4 pull against each other.** The guard recovers bearings for lost calls, but it also adds many poor ones.
- **One T1 limit is close to the noise.** Without a call, bearings must jump by 45 degrees or more between windows. The official
  run gave 60 (A) and 46 (B). Over 240 other seeds, sets of the same size give 50-75 (A) and 38-60 (B), and 28 % of the sets in B
  miss the limit. The limit stays as it is; read a narrow miss in B with that in mind, and score more seeds.
- **The recordings have gaps.** In at least two of them lost packets were filled with zeros (5.6 % and 2.1 % of the audio). T1 only
  draws stretches without a gap.
- **The weak channel** hears shared sound about 20 dB lower than the others, and its own noise is loud.
