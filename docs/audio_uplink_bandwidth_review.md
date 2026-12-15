# Audio Uplink Bandwidth Review — sirith_tetrahedral

*2026-07-12. Assessment of three reviewer-suggested bandwidth reductions for the
sirith_tetrahedral node (Pico 2W: RP2350 + CYW43439 Wi-Fi over SPI). Verdict up
front: the 24→20-bit suggestion rests on a false premise (the wire is already
16-bit), UDP and B-format+FLAC are review-only, and the levers that actually cut
bandwidth today are sample rate and (unattractively) channel count. No firmware
changes made.*

> **Since this review (paths current as of 2026-08-08).** The node protocol and uplink
> publisher were extracted out of `firmware/nodes/sirith_tetrahedral/src/` into the shared
> libraries — `NodeProtocol.cpp` now lives in `firmware/lib/minimap_node_runtime/`, and the
> lwIP raw-TCP `HttpFramePublisher.cpp` in `firmware/lib/minimap_transport_cyw43/`. Citations
> below have been repointed. The node's configured sample rate has also since dropped from
> 44 100 Hz to 32 000 Hz (`MMPR_NODECFG_AUDIO_SAMPLE_RATE_HZ`), which is the lever this review
> identified; the bandwidth figures below are as-measured at review time and have not been
> recomputed.

## 1. Current state

**Capture chain.** The IM73D122 PDM mics feed an ADAU7112, which performs
PDM→24-bit-PCM decimation in hardware and drives 4-channel TDM (4 slots × 32
bits, 24 valid bits) into the Pico. The Pico is a TDM master receiver via PIO
(`firmware/lib/minimap_audio_pico/src/mmpr_audio_rx.pio:43-59`) with DMA into a
32-bit ring. On read-out, every sample is truncated 24→16 bits by
`decodeLeftJustifiedSlotToPcm16`
(`firmware/lib/minimap_audio_pico/src/SirithPicoTdmSource.cpp:69-87`) — the
lower 8 bits of the ADAU7112's output are discarded on-device.

**Wire format.** Frames leave as raw interleaved int16 LE inside the binary
"MMB3" store-and-forward payload (`rawAudioBytes = samplesPerChannel * channels
* sizeof(int16_t)`, `firmware/lib/minimap_node_runtime/src/NodeProtocol.cpp:497-502`;
encoding tag `"pcm16le"`), POSTed over HTTP to `/api/v1/ingest/binary` using the
lwIP raw TCP API (`firmware/lib/minimap_transport_cyw43/src/HttpFramePublisher.cpp`).
The MMB3 per-frame header carries no bit-depth/encoding field; the Rust sidecar
decoder hardcodes 2 bytes/sample and `pcm16le_to_f32`
(`minimappr-ingest-sidecar/src/audio_payload.rs:238-242, 503`).

**Bandwidth math.** 44 100 Hz × 4 ch × 2 B = 352 800 B/s ≈ **2.82 Mbit/s** of
audio payload, plus MMB3/HTTP/TCP framing. Timeout sizing assumed a
conservative CYW43 goodput floor of **1.5 Mbit/s** (`kAssumedFloorKbitPerSec`).

> **Measured 2026-11-23** ([pico2w_cyw43_capacity_results.md](pico2w_cyw43_capacity_results.md)):
> sustained TCP goodput is **10.8 Mbit/s with BLE scan on** (worst 60 s run 9.0) and
> **13.5 Mbit/s with BLE off**, near the AP on a busy channel. That holds only with
> ≤ 8–16×MSS in flight; the production 32×MSS send buffer overfills the CYW43439
> packet pool and collapses goodput to ~2.5 Mbit/s. `kAssumedFloorKbitPerSec` is now
> 9000. The link was never the bottleneck at 2.82 Mbit/s; the field loss came from
> the HTTP timeout sitting below lwIP's 1.5 s RTO floor.

**Compute posture.** Everything (capture drain, publish, BLE, GPS, sensors)
runs on core0 at the stock 150 MHz; **core1 is idle**. There is no on-device
DSP or compression of any kind. Audio buffering is capped at 240 KiB (BLE on) /
300 KiB (BLE off) of the RP2350's 520 KiB SRAM to leave room for the
CYW43/lwIP/btstack heaps (`node_config.h:228-239`).

## 2. 20-bit audio — review only (premise invalid as a bandwidth saver)

The suggestion assumes the node transmits 24-bit audio. It does not: the wire
is already 16-bit. A packed 20-bit format (2.5 B/sample) would therefore be a
**+25% bandwidth increase**, not a reduction.

The legitimate framing is a *quality upgrade*: the IM73D122's dynamic range
(~105 dB, 122 dB SPL AOP) exceeds int16's 96 dB, so today's truncation discards
roughly 9 dB of headroom near the AOP. If that headroom ever matters (loud
close-range events clipping/quantizing), 20-bit packing is the right shape for
it — but it works against the bandwidth goal, so it is shelved.

If ever pursued, the change is end-to-end, not firmware-only:

- firmware bit-packing (5 bytes per 2 samples) in `NodeProtocol.cpp`;
- a new format/encoding byte in the MMB3 header (none exists today);
- decoder branches in `audio_payload.rs` and the Python ingest parity path
  (`tests/test_ingest_parity.py` and the `minimappr/` decoder).

## 3. TCP → UDP — review only

Modest win, real cost. TCP+HTTP framing overhead on this stream is small
(~5–10%); the substantive benefit of UDP is removing retransmit and
head-of-line-blocking stalls when the CYW43439's shared Wi-Fi/BLE airtime
transiently dips below the payload rate (power save is already disabled to
protect goodput, `WiFiSupport.cpp:55-61`).

Against that:

- it forfeits the existing store-and-forward reliability path
  (`beginBinaryStoreForwardPublish`, `HttpFramePublisher.cpp:1138`), which is
  what lets the node ride out server or link outages without losing frames;
- it requires a brand-new server ingest surface (the current endpoint is HTTP
  `POST /api/v1/ingest/binary`) plus sequence/loss/reorder handling — and the
  localization pipeline needs contiguous, timestamp-exact frames, so "just drop
  lost packets" degrades exactly the product this stream exists for.

Revisit only if measured loss under load shows TCP stalls (not raw link
capacity) are the failure mode.

## 4. B-format ambisonics + FLAC — review only (weakest option)

- **No channel reduction.** Tetrahedral A-format → first-order B-format is
  4 ch → 4 ch (W, X, Y, Z). Any saving would come entirely from FLAC
  compressing B-format better than raw capsules, which is marginal at best.
- **"Lossless reconstruction" does not hold in practice.** The server's A-to-B
  is frequency-domain: a per-bin Tikhonov-regularized pseudoinverse with
  centroid correction and spatial-alias low-passing of X/Y/Z
  (`minimappr-ingest-sidecar/ROADMAP.md:30-34`, `spatial_audio.rs`). That is
  not feasible on the RP2350, and a Pico-side fixed-point time-domain matrix is
  neither equivalent to it nor exactly invertible back to the capsule signals.
  It would also fork the calibrated server-side spatial pipeline and the
  Rust↔Python parity work built on raw capsule input.
- **FLAC itself is the salvageable kernel.** FLAC encode of the raw PCM16
  (fixed predictors, no B-format detour) on the idle core1 is computationally
  plausible at 4 ch/44.1 kHz and would keep the stream bit-exact. Typical
  saving ~30–50%, less on broadband ambient noise. But it is a significant
  firmware project — encoder port, RAM budget against the 240–300 KiB audio
  ceiling, variable-rate output vs. the fixed-size batch/timeout derivations in
  `node_config.h` — and a matching decoder branch server-side. Deferred; this
  is the only compression candidate worth a future spike.

## 5. Levers that actually cut bandwidth today

- **Sample rate.** 44.1 → 32 kHz is −27%; → 16 kHz is −64%. Already supported
  (`static_assert` allows 12–96 kHz, `node_config.h:646`) and already suggested
  in-code as the first packet-loss test (`node_config.h:100-101`). No server
  change needed. Quality cost is content above Nyquist, which matters mainly to
  classification, not localization.
- **Fewer channels.** Directly degrades the tetrahedral localization geometry —
  effectively off the table.
- **Measured (2026-11-23):** ~10.8 Mbit/s sustained with BLE on, so bandwidth
  levers are unnecessary up to 48 kHz × 4–5 ch. Fix the TCP/HTTP configuration
  first (send buffer 8×MSS, faster lwIP TCP timer, HTTP timeout ≥ 2 s, a larger
  time-sized queue). See
  [pico2w_cyw43_capacity_results.md](pico2w_cyw43_capacity_results.md).

## 6. Recommendation

Keep `pcm16le` over TCP as-is. If packet loss appears in the field, test
32 kHz first (config-only change). Treat FLAC-on-core1 as the only compression
idea worth a future spike, and drop the 20-bit and B-format items — the former
increases bandwidth relative to what is actually on the wire, the latter buys
nothing over FLAC alone while forking the spatial pipeline.
