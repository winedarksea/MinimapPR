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

## 10. Two outside code reviews, checked (2026-12-30)

Two reviewers read the code. Each claim was checked against the code, and the ones that would change our plans were measured.
The measuring scripts of that check were throwaway. The changes it led to were made on the same day: see "What was done" below.

**Result: one serious bug, one duplicate solver and a gap in the tests. The larger redesigns are not supported.** Points marked
"decided" are the owner's choices of 2026-12-30.

### What to do

| Order | Change | Evidence | Effort |
|---|---|---|---|
| 1 | V1: stop losing the node position error in direct ingest | measured **[sim]** | small |
| 2 | V2: measure stated regions through the route that production uses | code | small |
| 3 | V3: one script per test group, with all 64 range cells every night | code | small to medium |
| 4 | V4: run the gate for the network curvature guard | recorded earlier, not re-run | small |
| 5 | V5: drop the duplicate solver `srp_phat`, keep ESPRIT | measured **[real noise]** and **[sim]** | small; can be part of V1 |

### What was done (2026-12-30)

| | Outcome |
|---|---|
| V1 | **Fixed.** All Python solvers share one solve (`minimappr/core/cartesian_localization.py`), so none can miss a term again. Coverage below |
| V2 | **Fixed.** The measuring scripts solve through the dispatcher. `scripts/quick_localization_check.py OLD NEW` compares two checkouts in about half a minute |
| V3 | **Done.** `scripts/test_groups/` holds one script per group, and all 64 range cells run by default. A ladder at published source levels goes out to 1 km; it reports and enforces nothing |
| V4 | **Gate run, guard stays off.** It takes away right positions at 100 m and 1 km (tables under V4) |
| V5 | **Done.** `srp_phat` is gone from Python. A saved `srp_phat` stops the server at startup and names the file it is in |

**V1, share of 95 % regions that hold the truth [sim].** Production route, 1,000 calls per row, limits 90-98 %:

| Stated position error | 5 single microphones, 60 m: before -> after | 3 tetras, 50 m: before -> after |
|---|---|---|
| 0.3 m | 33.8 -> **92.7 %** | 9.9 -> **95.9 %** |
| 1.5 m | 42.7 -> **94.7 %** | 7.1 -> **95.4 %** |
| 3 m | 55.4 -> **95.2 %** | 12.2 -> **95.0 %** |

On 390 mixed scenes no position moved (error ratio 1.000), and coverage where nodes are off their stated place rose from 49 to 77 %.
Those scenes also have echoes, noise and moving air, which the region still does not fully cover.

**Found on the way, still open** (`TODO.md`): the sidecar route widens the position share for low sounds, as direct ingest did, and for
one array the position term can be hundreds of metres along the line of sight.

### V1. The node position error is lost in Python direct ingest. Fix first.

- **Problem.** Direct ingest is the default. With four or more microphones it always picks the solver named `esprit`, `music` or
  `srp_phat`. None of the three accepts `node_position_std_m`, and `_call_localizer` in
  `minimappr/core/localization_dispatch.py` drops it without a warning. A stated GPS or survey error then has no effect on
  the region. The sidecar route, the three-microphone solve and the plain `gcc_phat` engine do use it.
- **Evidence [sim].** Share of 95 % regions that hold the truth. 100 calls per row, one clear caller, node positions wrong by the
  stated amount, GPS clocks:

  | Layout | Stated position error | Today's default | Same solve with the term |
  |---|---|---|---|
  | 5 single microphones, 60 m | 1.5 m | 48 % | 97 % |
  | 5 single microphones, 60 m | 3 m | 43 % | 97 % |
  | 3 tetras, 50 m | 1.5 m | **0 %** | 92 % |
  | 3 tetras, 50 m | 3 m | **0 %** | 93 % |

  The positions are the same in both columns; only the region changes. For the tetras today's region is about 0.05 m wide where
  the median error is 1.9 to 3.7 m. A second run moved the shares by up to 8 points.
- **It also affects bearing fusion** (off by default). `_maybe_fuse_multi_node_bearing` in `minimappr/core/fusion_node.py` subtracts
  the position error from the bearing's width, because it assumes that the solve added it. On this route it did not. A second fault
  sat behind it: for low sounds the dispatcher widened the position share together with the rest, and fusion then subtracted too
  little. Both are fixed for 3D direct ingest. The sidecar route still has the second one.
- **Change (decided).** All three solvers share `_localize_cartesian` in `minimappr/core/advanced_localization.py`. Add the term there and
  pass it through. Drop `srp_phat` as a duplicate and keep ESPRIT (V5). Make the dispatcher refuse a solver that cannot take a
  stated position error, as it already does for clock errors: it then falls back to `gcc_phat`.
- **Until then:** `MINIMAPPR_LOCALIZATION_STRATEGY=fixed` with `MINIMAPPR_LOCALIZATION_ALGORITHM=gcc_phat` selects the engine
  that keeps the term. Not yet tried on a live server.
- **Accept if** a test through `build_localizer_from_settings` holds the truth in 90-98 % of cases at 0.3, 1.5 and 3 m for both layouts,
  and the positions do not move.

### V2. Our region measurements take a different route from production

`scripts/measure_pair_timing_weights.py`, `measure_bearing_band.py` and `measure_noise_realism.py` call the `gcc_phat` engine directly.
Bearings of one node are the same either way (V5), so the bearing results in this document stand. Regions are not the same: the "direct" region
shares measured with wrong node positions are better than what direct ingest publishes. Score T5 through the dispatcher, and repeat
those rows after V1.

### V3. The tests miss the known failures

- No workflow in `.github/workflows` runs pytest or has a schedule. The Rust half of the parity fixtures is checked, the Python half is not.
- The default run covers 6 of the 64 range cells, and none of the five known failures is among them. All 64 need
  `MINIMAPPR_ENABLE_RANGE_MATRIX_FULL=1`.
- The nearest sensor always hears the call at 30 dB, so the 1 km cells test geometry and not faintness. The long-range ladder tests
  faint calls, with spreading and air absorption, but only on request (about 15 minutes).
- Nothing in the tests or simulators models sound losing its shape between distant nodes. T5's random delays do not cover that either.
- **Change (decided).** Tests stay local for now, but must be easy to move to GitHub Actions later:
  - one script for each group: quick Python tests, parity, range matrix, ladder. A workflow then only has to call the script;
  - no fixed home folders or machine names. Paths come from environment variables with defaults inside the repository;
  - a test that needs private recordings skips with a clear message, as the fixture loader already does;
  - the 64 cells and the ladder run nightly, next to `scripts/nightly_sim_gates.sh`, and can be split into parts that run side by side.
- **The 1 km claim (decided): loud sounds only.** Gunshots, howls and vehicles at realistic source levels must give a position where the nodes
  stand far enough apart, and otherwise a correct bearing. Each bird type gets its own shorter tested range. Today the ladder
  scales every sound to a chosen signal-to-noise ratio, so it needs a source level for each type before it can test this.
- **Result at published source levels, 2026-12-30 [sim]** (3 tetras in a triangle, sides 80 m and 400 m; one run per path, reported only):

  | | Sidecar | Python direct ingest |
  |---|---|---|
  | Gunshots detected to | 1 km (22 of 22) | 1 km (22 of 22) |
  | Vehicles detected to | 250 m | 250 m, 1 of 4 at 500 m |
  | Howls detected to | 250 m, 1 of 4 at 500 m | 250 m, 3 of 4 at 500 m |
  | Loud sounds that meet the rule | 16 of 66 | 0 of 66 |
  | Sounds with a claimed range | 32 of 78 | **none**, not even at 30 m |
  | Right label | 1 of 78 | 9 of 78, birds only |
  | Time without rendering | 9 min | 19 min (goal 15) |

  - Vehicles and howls at 1 km reach the nodes at about 0 dB signal-to-noise ratio. The oracle does not expect them to be heard.
  - One gunshot at 1 km has a bearing about 90 degrees off on both paths.
  - Direct ingest solves the position but rates its range as weak (observability 0.002 to 0.06), so it is shown as a bearing. The code
    before these changes gives the same values.
  - Direct ingest dropped 9 candidates as `buffer_lag_timeout`. Its replay runs 1.3 to 1.5 times slower than real time, so this may
    come from the replay and not from the product.

### V4. The 82 m and 981 m failures already have a fix, which is switched off

- **Cause.** The four nodes stand about 10 m apart, and the source is 100 m or 1 km away. A false point about 20 m away explains
  the clock and position errors as a curved wavefront, so the solve claims a 3D fix there.
- **Fix.** `localization_network_curvature_guard_enabled` turns such a fix into a bearing. The test file records that both cells pass with it.
  This is the observability check that reviewer 2 asks for.
- **Correction.** Until V1 was fixed the flag reached only the `gcc_phat` engine. In direct ingest `srp_phat`, `music` and `esprit`
  ignored it, so it did nothing there for four or more microphones. In the sidecar route the app's Python solve applies it. The Rust copy
  is used only by E8 and the parity tests.
- **Gate, 2026-12-30 [sim]: it fails, so the guard stays off.** The limits were fixed before the runs.

  | Route | Runs | Result |
  |---|---|---|
  | Direct ingest | 64 cells, 20 seeds, off and on | **Fail.** Four cells lose right positions |
  | Sidecar | 64 cells, 10 runs, off and on | **Fail.** At 1 km, GPS clocks and positions, 10 of 10 right positions (14 m off) become a bearing. Both NTP cells pass 10 of 10 with the guard, against 2 and 0 without. One run of 1,280 broke on a refused connection; it cannot change the result |
  | E8 | 400 seeds, 500 calls, paired | Pass. Recall 51.6 -> 51.0 % (-0.6 points [-1.4, 0.0]); coverage 90.3 % both. It changed only 7 calls |

  | Direct ingest, four nodes about 10 m apart | Right positions, off -> on | Median error, off -> on |
  |---|---|---|
  | 100 m, GPS clocks, GPS positions | 12 of 20 -> 0 | 21 -> 50 m |
  | 100 m, NTP clocks, GPS positions | 20 of 20 -> 0 | 6.5 -> 50 m |
  | 100 m, NTP clocks, hand-measured | 20 of 20 -> 0 | 5.2 -> 50 m |
  | 1 km, NTP clocks, hand-measured | 1 of 20 -> 0 | 533 -> 950 m |

- **How much is lost.** The server already shows all of these positions as a bearing, because their range is weak. No position that was
  claimed as one was lost. The guard also helps: cells with a planar array and a point node pass 20 of 20 instead of 5 to 15. The limit
  made no exception for weak positions, so the result stands.
- **Before a second try:**
  - a refused fix gets the residual of its 50 m placeholder instead of that of the distant fit. In one case confidence fell from 0.07 to
    4e-11 for a good bearing (`cartesian_tdoa.py`, and the same in Rust);
  - keep the near point as a weak position when its range is weak anyway;
  - the guard does not know the node position error. With GPS clocks and nodes 1.5 to 3 m off, 32 of 240 runs had a false near point
    without the guard and 18 with it. Simply adding the error to the pair noise refuses too many good fixes.

### V5. Which solvers to keep

Decided: keep at least one solver besides `gcc_phat`, give it the position term, and drop only what is useless. Compared with
`gcc_phat` on the same scenes (ratio of errors, 95 % intervals over seeds for the networks):

| Solver | One tetra, bearing **[real noise]** | 3 tetras 12 m apart, bearing **[sim]** | Same, p90 position error **[sim]** | Verdict |
|---|---|---|---|---|
| `srp_phat` | identical | identical | identical | **Drop.** It is the same solve under another name, and not a direct SRP |
| `esprit` | 1.00 and 1.01 | 0.99 [0.95, 1.09] | **0.35 [0.15, 0.85]** | **Keep** |
| `music` | 1.00 and 1.01 | 0.99 [0.92, 1.06] | 0.72 [0.21, 2.08] | Not useless, no proven gain. Keep while it costs nothing |

- Reviewer 2 calls ESPRIT and MUSIC fragile on a small array. They do no harm here, because they only give a weak starting direction to the
  same least-squares solve. For the same reason they do not improve bearings.
- ESPRIT's gain is in the runaway positions (p90 from about 3,000 to 1,000 m, 198 scenes); the median does not change. An earlier set of 71 scenes
  pointed the same way without proving it (0.75 [0.33, 1.40]).
- **Worth testing:** the default uses ESPRIT only for arrays up to 0.35 m, where it changes nothing, and `srp_phat` for networks of tetras,
  where ESPRIT might help. Test ESPRIT there with real noise, echoes and two callers before changing the choice. See also I4.

### Proposals that we should not follow

| Proposal | What we found |
|---|---|
| Use the sidecar's direct SRP position as the main answer | On E8 (265 calls, today's code) it finds half as many calls: recall 0.24 against 0.49, with the same median error (1.1 and 1.0 m) **[sim]**. The sound part of the idea, not trusting one peak per pair, is I3, and I3 has real evidence |
| Replace "unmodified PHAT" with an exponent of 0.5-0.8 | Already 0.7 everywhere, and band-limited. On the gunshots 0.7 puts 49 % within 25 m, 0.5 gives 43 % and 1.0 gives 33 % **[real]** |
| Only low frequencies (below 500 Hz) between distant nodes | No gain on the gunshots: 43 % against 49 %, difference -0.15 to +0.03 **[real]** |
| Loudness envelopes between distant nodes | Not proven: 52 % against 49 %, difference -0.02 to +0.08; median 20.8 against 33.0 m **[real]**. Worth adding as extra candidate peaks when I3 is built |
| Add online tracking | Exists: a Kalman tracker with an outlier gate runs live. Only tracking from bearings alone is missing |
| Use the temperature for the sound speed | Exists, if a node reports it. Otherwise 20 C is assumed, which is about 3.5 % wrong at 0 C. Reading it from Home Assistant is in `TODO.md` |
| Model the clock error shared by all pairs of a node | Exists in the 3D solve. Still missing in the 2D solve (`TODO.md`) |

The gunshot rows use 161 tests from nine firing positions. The differences are 95 % intervals over positions. They are loud
impulses, so they say little about faint calls. T3 depends on rounding (section 9), so differences of a few points mean nothing.

### Confirmed, but not urgent

- **Node heading error is in no stated region.** Today this does no visible harm. For one tetra, a node turned by 10 degrees still
  gave regions that held the true bearing in all 240 cases, because the stated error is already 16 to 40 degrees. With three tetras
  50 m apart, a heading error of 10 degrees did not move the position **[sim]**. Add a heading term before
  `multi_node_bearing_fusion_enabled` goes on. By then the bearing region must also shrink for clear calls, where the real error
  was 0.1 degrees.
- **The amplitude range setting does nothing in direct ingest.** `localization_amplitude_range_prior_enabled` acts only on audio from the
  sidecar. It is off by default. Its description in `config.py` now says so.
- **Wind and sound speed in the region:** correct, and already I5.
- **Frequency bands chosen from the classifier's label:** correct that we have none. The band is chosen before the sound is classified, so this
  needs a second solve. Not measured.
