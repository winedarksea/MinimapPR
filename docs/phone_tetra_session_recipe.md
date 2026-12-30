# Phones and tetras: short session recipe

How to record phones and tetra nodes together outdoors, and turn each session
into one bundle with everything on GPS time. The phones play sweeps and record;
the tetras record through the server. The general rules (site frame, node survey,
validation) are in [field_capture_protocol.md](field_capture_protocol.md).

Plan on **many 2-minute sessions**, one per layout. A short session loses little
when something goes wrong, and each one is aligned on its own.

## What each layout can tell you

A phone's clock is only *checked* when several paths agree about it.

| Layout | What you get |
|---|---|
| 2 phones + 2 tetras, or 3 phones + 1 tetra, in different directions | Checked phone clocks, about 0.1 ms in simulation. Use this for scoring |
| 1 phone + 2 tetras | Clock not checked: stated to about ±1.1 ms |
| 1 phone + 1 tetra | Shows the chain works, and the drift. Clock stated to about ±1.5 ms, and only right if the tape is right and the line of sight is clear. It cannot reveal a blocked path or a wrong tape measurement, and does not cross-check the tetra's yaw |

## Before the first session

1. On the laptop: `adb` found (`ADB`, or on the PATH), each phone listed in
   `scripts/chirp_lab/devices.json` and running a debug build of the field app.
2. Tetras: GPS locked, position and orientation entered as overrides
   (protocol section 4).
3. Set each phone's volume once, and keep it all day.

## For each layout

1. Place the phones with a clear line to every tetra. Nothing moves until the
   session has ended.
2. Tape every phone in the site frame: x east, y north, z up, to the phone's
   microphone, with an honest accuracy.
3. Measure the distance from each phone's speaker to its own microphone.
4. Write down temperature and wind.
5. Record:

   ```sh
   python scripts/chirp_lab/run_chirp_lab.py session --server http://HOST:8080 \
       --phone pixel7a --phone pixel3a \
       --taped pixel7a=6.00,9.00,1.20@0.05 --taped pixel3a=-8.00,5.00,1.00@0.05 \
       --self-path pixel7a=0.15 --self-path pixel3a=0.14 \
       --label meadow
   ```

   It starts the server capture, starts the phones, gives each phone its own time
   slot, stops everything, pulls the recordings and files it all under
   `data/field_sessions/`. It exits 1 and lists every `PROBLEM` if anything is
   missing.
6. Read the summary: every phone `pulled=True`, sweeps played, and a server
   bundle. If a phone or the server dropped out, run this before moving on:

   ```sh
   python scripts/chirp_lab/run_chirp_lab.py session-recover data/field_sessions/<session>
   ```

The slots allow for 200 m between a phone and the farthest receiver. For longer
paths pass `--max-distance-m`; otherwise two sweeps can overlap at a far tetra.
`gnss_fixes` can read one low; that is harmless.

## When to use 5 minutes

Use 2 minutes by default. Go to 5 minutes for faint, long-range layouts, which
need more sweeps, or to measure clock drift.
Both ends must be raised, or the server stops the capture at 120 s:

- server: `MINIMAPPR_CALIBRATION_MAX_DURATION_S=300`, then restart it;
- session: `--capture-seconds 300`.

## Align and score

```sh
python scripts/align_phone_session.py data/field_sessions/*/alignment_session.json --output-dir aligned/
python -m minimappr.calibration.bundle_validation aligned/<session>_merged.zip
```

Do this for the first session before leaving the site. For each session it writes
`<session>_merged.zip` (phones as extra nodes, sweeps as ground truth) and
`<session>_alignment.json` (clocks, accuracy, tetra bearing and range errors).

How to read it:

- **NOT CHECKED**: one blocked path or one wrong position could shift this clock
  unnoticed. Its stated error allows for that. Add a phone or a tetra.
- **Microphone(s) left out**: a tetra with dead microphones still helps to time the
  phones, but with fewer than three it cannot check its own heading.
- **Phone left out**: the reason is printed. Nothing is guessed.
- `node_gap_fraction_high` and `ground_truth_accuracy_coarse_for_range` on a
  merged bundle are expected: phones start after the server, and at 1 m even a
  taped position is coarse.
- In the merged bundle a playing phone also hears itself, so scores with phones
  flatter the network. `--phones-as-reference` leaves the phones out of
  localization. `tetras_and_other_phones` in the report never uses the playing
  phone.

## Known limits

- Tested with one real phone. Several phones are tested with simulated audio only.
- Very faint sweeps (10 dB below the noise) come out about 0.3 ms late, and the
  stated error does not cover it. Keep far phones loud enough to hear.
- A session whose phones are placed by GNSS alone may be refused although it is
  good (2 of 48 simulated sessions). Tape the phones.
