# Board Redesign Assessment — 5×PDM Planar Node (RP2354A + ESP32-C5)

*Revised 2026-11-23 after the Pico 2 W / CYW43439 capacity bench
(`docs/pico2w_cyw43_capacity_results.md`). The bench changed the bandwidth argument for
this board; §2 is new and §3 is rewritten around it. The rest of the hardware review
stands, with small corrections.*

*Revised 2026-11-24 after checking the pin map and part claims against the RP2350 and
ESP32-C5 datasheets and Espressif's repos. That check changed three board decisions
(TL;DR, last bullet).*

**Which document holds what.** This document holds the reasoning. The pin map and the
board designer's checklist live only in `firmware/nodes/sirith_planar/HARDWARE_REVIEW.md`.

## TL;DR

**Proceed with the planar board, as an additional node type alongside the tetrahedral.**
The reasons have changed:

- **The ADAU7112 removal and the flat, machine-assembled board** are still good reasons
  and are unaffected by the bench.
- **"The CYW43 gSPI link is a bandwidth bottleneck" is no longer a reason.** The bench
  measured 10.8–13.5 Mbit/s of TCP goodput through the CYW43439, against 3.84 Mbit/s
  for 5 × 48 kHz × 16-bit. The ~45 % field loss was a firmware fault (send buffer,
  TCP timer and HTTP timeout settings), now fixed on the tetra nodes.
- **The ESP32-C5 is still worth having**, for three narrower, measured reasons: it can
  use 5 GHz, it moves the Wi-Fi/BLE stacks' RAM off the RP2350, and it is the only
  route to sustained 96 kHz streaming. On Espressif's own figures 192 kHz is marginal
  even on the C5 (§2).
- **New board-level consequence: populate the PSRAM, don't just reserve its pin.** The
  loss that remained after the fixes came from radio stalls of 0.6–1.2 s outlasting
  a RAM-capped queue. At 5 × 48 kHz the planar's internal RAM holds under ~0.7 s (§2).
- **Bench the C5 link before committing the board.** The Pico's limit turned out to be
  the firmware stack, not the silicon, and the C5 path is an entirely new stack. The
  bench tooling already exists (§3).
- **The datasheet check changed three board decisions (2026-11-24):**
  - **The ESP32-C5 UART moves from GP28/29 to GP24/25.** GP28/29 are UART0, the same
    UART as the GPS on GP12/13 (§7).
  - **The SDIO reservation is dropped.** SPI goes to the C5's dedicated SPI pins,
    which frees two RP2350 GPIOs and the C5's USB debug pins (§3).
  - **The oscillator is a dual footprint:** a 12.288 MHz crystal fitted, with a
    CMOS-output TCXO as the option. USB boot at 12.288 MHz needs OTP programming, so
    an SWD header is required (§5).

Two corrections to the original plan still apply:

1. **The RP2350 has no SDIO host controller.** esp-serial-flasher's SDIO path and
   ESP-Hosted's SDIO transport both assume a real SDIO host peripheral (their reference
   host is the ESP32-P4). On the RP2350 that means building a PIO-based 4-bit SDIO host
   and porting two Espressif host stacks to it: a large, unbudgeted firmware project.
2. **UART is the flashing path.** esp-serial-flasher's SDIO support is explicitly
   experimental (C5/C6 targets only); its UART path is mature and has a first-party Pi
   Pico host example. No USB is needed on the C5: UART TX/RX + EN (reset) + the boot
   strap pin (C5 GPIO28) from the RP2350 is the whole flashing harness, and the same
   UART doubles as the C5 console.

Architecture: keep the RP2350 (RP2354A), flash the C5 over UART, skip ESP-Hosted, and
run a thin custom bridge firmware on the C5 (SPI slave → HTTP POST proxy).

## 1. PDM → MCU: RP2350 vs STM32U575

**Data rate.** 5 mics at a 3.072 MHz PDM clock is 15.36 Mbit/s raw ≈ 1.92 MB/s into
RAM. That is trivial for PIO + DMA on the RP2350. The work is in the decimation:

- **RP2350 (software CIC on core 1).** A LUT-based CIC/FIR (process the bitstream a
  byte at a time through precomputed partial-sum tables) is the standard trick. 5
  channels × 48 kHz output fits within one 150 MHz M33; the rough budget is 20–40 M
  cycles/s for a CIC4 + compensation FIR. The FPU/DSP extensions help on the post-CIC
  stages. Single-mic PDM was done in software even on the RP2040.
- **STM32U575 (MDF hardware).** MDF1 has 6 filter channels with hardware sinc filters
  and DMA-to-memory, a near-perfect fit for 5 mics at zero CPU cost. ADF1 adds a 7th
  audio channel with hardware sound-activity detection. It also has 786 KB SRAM vs the
  RP2350's 520 KB, and SDMMC peripherals that speak SDIO.

**PIO layout that shapes the schematic.** PDM mics support L/R select: two mics can
share one data line (one drives on the rising edge, one on the falling). Wire the 5
mics as 2+2+1 on three data lines and a single PIO state machine clocks and captures
all of them. Core 1 deinterleaves during the CIC pass. PIO `in` pins must be
contiguous, so reserve the block early in pin planning.

**Verdict: RP2354A.** The U575 is architecturally cleaner only if you stay with
ESP-Hosted over SDIO. It means abandoning the pico-sdk codebase (PIO capture, PPS
capture hardening, the whole sirith firmware) and a higher BOM. With the SPI bridge
below, its advantages mostly evaporate. The RP2354A's 2 MB in-package flash also
removes the external QSPI flash chip.

## 2. Bandwidth: what the bench measured and what it means for this board

All figures are from `docs/pico2w_cyw43_capacity_results.md` (2026-11-23, Pico 2 W,
near the AP at −34 to −40 dBm, on a crowded 2.4 GHz channel).

### What limited the Pico

| Belief before the bench | Measured |
|---|---|
| The CYW43439 / gSPI link tops out near the audio payload rate | 13.5 Mbit/s with BLE off, 10.8 with BLE on (worst run 9.0), peaks above 17 |
| ~45 % field loss is a radio limit | A firmware death spiral, reproduced on the bench at every config and removed by three settings |
| Higher sample rates need a different radio | True only above ~7 Mbit/s of payload (below) |

The spiral had three parts, all in the node's own stack:

1. **Too many bytes in flight.** A 32×MSS TCP send buffer filled the CYW43's shared
   TX/RX packet pool, so the chip dropped inbound ACKs. Capping it at 8×MSS took a
   saturating sender from ~2.5 to 12–15 Mbit/s.
2. **A slow retransmit timer.** lwIP's RTO floor is about three slow-timer ticks:
   1.5 s at the default 250 ms tick, on a link with ~3 ms RTT.
3. **A timeout shorter than a loss recovery.** The HTTP publisher aborted the request
   after ~425 ms, before the 1.5 s retransmit could fire, then reconnected while the
   ~300 ms queue overflowed.

With those fixed (now the tetra defaults), loss fell to 0–0.7 %. What remains is
occasional 0.6–1.2 s stalls on the contended channel. They cause loss only because
the queue, capped by RAM, is shorter than the stall.

### Payload rates against the measured link

16-bit samples; margin is measured CYW43 goodput ÷ payload. The bench's pass gate was
1.5×.

| Stream | Payload (Mbit/s) | CYW43, BLE on (10.8) | CYW43, BLE off (13.5) | Needs the C5? |
|---|---|---|---|---|
| 4 × 48 kHz (tetra today) | 3.07 | 3.5× | 4.4× | No. 0 lost in 10 min with BLE on |
| 5 × 48 kHz (planar baseline) | 3.84 | 2.8× | 3.5× | Not for throughput. 34 lost in 10 min with BLE off, 1,150 with BLE on |
| 5 × 96 kHz | 7.68 | 1.4× | 1.8× | Yes for sustained streaming with BLE on |
| 5 × 192 kHz | 15.36 | 0.7× | 0.9× | Beyond the CYW43 outright, and marginal on the C5 (below) |

### What the C5 is for now

- **5 GHz.** The residual stalls are a property of the crowded 2.4 GHz channel (MAC
  retry rate 24–34 %), and the CYW43439 is 2.4 GHz only. This is the strongest
  remaining argument. The field position (−65 to −75 dBm) was not measured, so the
  near-AP numbers above are a best case for the CYW43.
- **RAM.** With the CYW43, lwIP and BTstack on the RP2350, the tetra runs a 360 KB
  audio budget with only 43–62 KB of heap left. A planar build has none of those
  stacks, so that RAM goes to the queue instead.
- **BLE coexistence.** The BLE passive scan cost the CYW43 about 20 % of goodput and
  most of the 5 × 48 kHz loss. The C5 also time-shares one RF path between Wi-Fi and
  BLE, on 5 GHz as well as 2.4 GHz (ESP-IDF coexistence guide), so this may not go
  away; measure it rather than assume it.
- **Headroom for 96 kHz.** See the table above and the C5 figures below.

### What the C5 does not fix by itself

- **The C5's Wi-Fi is not much faster than the CYW43 measured.** Espressif's
  published open-air TCP transmit figure for a standalone C5 is about 20 Mbit/s on
  both bands (50 in a shield box). ESP-Hosted measured 23 Mbit/s of TCP upload
  through a C5 at 5 GHz. Against the 1.5× gate:

  | Stream | Payload (Mbit/s) | Margin at 20 Mbit/s |
  |---|---|---|
  | 5 × 48 kHz | 3.84 | 5.2× |
  | 5 × 96 kHz | 7.68 | 2.6× |
  | 5 × 192 kHz | 15.36 | 1.3× |

  These are vendor figures at an unstated range, so the bench still decides. On
  them, 96 kHz streaming is realistic and 192 kHz is not.
- **The SPI link has a similar ceiling.** The C5's SPI slave is rated to 40 MHz.
  ESP-Hosted measured 25–26 Mbit/s raw over full-duplex SPI at 40 MHz on sibling
  chips (C2, C3, C61, S2); there is no published C5 SPI figure. The planar firmware
  defaults to 20 MHz. Scaling the measured figure by clock rate gives roughly
  12–13 Mbit/s there (an estimate): 3.3× for 48 kHz, 1.6× for 96 kHz, and less than
  the 192 kHz payload. 96 kHz streaming therefore needs the 40 MHz clock.
- **Stalls still happen on 5 GHz.** A DFS channel change or a roam is a multi-second
  outage. The queue has to cover it.
- **A new stack has new faults of the same kind.** See §3.

### Board consequence: queue depth and PSRAM

At 5 × 48 kHz × 16-bit the audio is 480 KB/s. The planar's audio RAM budget is 352 KB
(`kAudioBufferRamCeiling`), shared with the capture ring, so the publish queue holds
under ~0.7 s. That is shorter than the stalls measured on the bench. At 96 kHz it
halves.

**Recommendation: fit the PSRAM on the first board spin** (QMI CS1n on GP0, already
reserved). 8 MB holds about 16 s of 5 × 48 kHz audio. This turns a radio stall from
lost audio into delayed audio, which is the first of the core release requirements.
It is cheap relative to respinning the board later.

The RP2354A's QSPI pins are bonded out for exactly this, and the hardware design
guide shows a PSRAM on GP0 (datasheet §14.3, design guide §3.2). The board needs a
10 kΩ pull-up on the chip select and 3.3 V on both IOVDD and QSPI_IOVDD. Firmware
has to set the QMI timing for PSRAM refresh (`M1_TIMING`) and use the SDK's
`xip_cache_clean_all()`, which works around a cache erratum with two QSPI devices.

### Option considered and rejected: planar board with the CYW43

Keeping the CYW43439 on the planar would reuse the now-fixed lwIP publisher unchanged
and delete the whole C5 transport project. It is viable at 5 × 48 kHz. It is rejected
because it stays on 2.4 GHz, keeps the radio stacks' RAM on the RP2350, has no margin
for 96 kHz with BLE on, and the field-range case is unmeasured.

## 3. RP2350 → ESP32-C5 transport

### Facts verified from Espressif's repos

Re-checked 2026-11-24 against the ESP32-C5 datasheet v1.5, the WROOM-1 module
datasheet v1.3, ESP-IDF, esp-serial-flasher v2.1.0 and esp-hosted-mcu 3.x.

- **ESP32-C5 SDIO slave.** Supported on production silicon (chip revision v1.0 and
  later) and in esp-hosted-mcu, which publishes 72–81 Mbit/s raw over 4-bit SDIO at
  40 MHz with an ESP32-P4 host. The pins are fixed: GPIO7–10, 13 and 14. GPIO13/14
  are also the C5's USB pins.
- **esp-serial-flasher.** Supports UART, USB-CDC, SPI (RAM-only) and SDIO. SDIO is
  experimental, covers C5/C6 targets only, and its only host port is ESP-IDF. The
  UART path is mature and has a Pico port (`examples/pi_pico_example`, RP2040 and
  RP2350) that takes one boot pin and one reset pin, which is all the C5 needs. It
  connects at 115200 baud and switches up after sync; the examples use 230400.
- **C5 download mode.** GPIO28 low while EN rises selects UART or USB download.
  GPIO27 must read high, which its internal pull-up does. Hold the strap for at
  least 3 ms after EN rises. SDIO download would need GPIO26, 27 and 28 all low.
- **ESP-Hosted host driver.** Working host ports exist for ESP-IDF and Linux only.
  The STM32 port directory is an empty placeholder, and there is no RP2040/RP2350
  port.

### Recommended architecture

- **Flash path:** RP2350 UART1 (GP24/GP25) ↔ C5 UART0 (GPIO12/GPIO11), plus EN
  (GP14) and the GPIO28 boot strap (GP15), with esp-serial-flasher. Connect at
  115200 and switch up after sync; 921600 is the target, to be confirmed on the
  bench. The same UART is the C5 console.
- **Bench flashing and debug:** bring the C5's USB serial/JTAG pins (GPIO13/14) to
  test pads. The bridge firmware can then be flashed and debugged from a laptop
  without the RP2350 in the path.
- **Data path:** skip ESP-Hosted. The traffic is one-directional bulk audio plus a
  trickle of control, so the C5 does not need to present a network interface to the
  RP2350. A small IDF app on the C5 acts as an SPI slave, receives framed MMB3 bodies
  and performs the HTTP POST itself (plan decision D6). Use TCP, not UDP: the release
  requirement is to minimise gaps, and UDP would turn every lost datagram into one.
  The SPI lines go to the C5's dedicated SPI pins (GPIO6 clock, GPIO7 in, GPIO2 out,
  GPIO10 chip select), rated to 40 MHz in slave mode.
- **Flow-control lines:** two C5 outputs to the RP2350. "Response ready" (C5 GPIO4 →
  GP11) is the existing host-wake line. "Ready for frame" (C5 GPIO1 → GP16) is new
  and unused in firmware today. Espressif's SPI slave examples and ESP-Hosted both
  use one so the host never clocks data before the slave has queued a buffer; it
  is routed now because it costs one spare pin.
- **No SDIO reservation (decided 2026-11-24).** The earlier pin map wired the SPI
  lines to the C5's SDIO DAT pins and held GP16/GP17 for SDIO CLK/CMD. That is
  dropped, for three reasons. The C5's Wi-Fi (about 20 Mbit/s of TCP upload) is the
  ceiling, not the bus, so SDIO's 72 Mbit/s would not reach the server. The RP2350
  side would need a PIO SDIO host plus an ESP-Hosted port. And the SDIO DAT2/DAT3
  pins are the C5's only USB pins.
- **If you want the full netif model** (so the node keeps its lwIP HTTP client
  unchanged), that is the one argument for STM32U575 + real SDIO + ESP-Hosted. It
  also means porting ESP-Hosted's host layer, which Espressif ships for STM32 only
  as a placeholder.

### Design rules carried over from the bench

The Pico failed on the interaction between layers, not on any one part. The bridge has
more layers (RP2350 queue → SPI → C5 buffer → C5 lwIP → Wi-Fi), so apply the same
rules to each:

1. **Bound the bytes in flight at every hop, with backpressure to the RP2350.** The
   C5 must refuse or delay a frame it cannot buffer, never drop it silently. Size the
   C5's TCP send buffer deliberately; ESP-IDF also uses lwIP.
2. **Every timeout must be longer than the worst recovery of the layer below it.**
   Check the C5's TCP retransmit timing before choosing the POST timeout, and choose
   the RP2350's link timeout above that.
3. **Queue depth must exceed the longest stall you intend to survive.** See PSRAM
   above.
4. **Instrument both sides from day one.** The bench was only diagnosable once the
   node reported upload time vs server wait, queue high-water and free heap.
   `LINK_STATUS` should carry RSSI, channel, retry counts and C5 buffer high-water.

**Planar code status.** The planar config had been copied from the tetra before the
bench fixes and broke rules 1–3. Fixed 2026-11-23 (`sirith_planar/include/node_config.h`,
`minimap_transport_espc5`):

| Setting | Before | Now |
|---|---|---|
| Publish queue (PDM mode, 5 × 48 kHz) | ~290 ms (target 300 ms; RAM budget double-counted the frame ring as uint32) | 565 ms (target 1000 ms, RAM-capped); 693 ms synthetic |
| SPI clock to the C5 | 4 MHz (1.04× the 3.84 Mbit/s payload) | 20 MHz, with a static_assert for ≥ 2× payload |
| Timeout chain | Host 150–850 ms; the C5 had no deadline | Bridge deadline 3000 ms, sent in every DATA_POST; host waits 3262 ms per attempt, enforced by static_assert |
| Bridge can't buffer a frame | Undefined; silent drop looked like a slow server | POST_STATUS `kEspC5BridgeStatusBusy`; host resends the kept frame |
| Link telemetry | linkUp, RSSI | + channel, band, TCP retransmits, bridge buffer high-water, busy refusals; upload/server-wait split filled |
| `kAssumedFloorKbitPerSec` | 15000, unmeasured | Removed; the timeout derives from the SPI rate |

All of these are `-D` overridable (`ESP_SPI_BAUD_HZ`, `BRIDGE_POST_DEADLINE_MS`,
`HOST_RESPONSE_TIMEOUT_MS`, `TARGET_QUEUE_MS`, `AUDIO_BUFFER_RAM_CEILING_KB`) and should be
re-derived from the bench below. The C5's SPI slave is rated to 40 MHz, but the clock
this link sustains and the C5's TCP recovery time are still unmeasured. At 96 kHz the
queue falls to 234 ms, which is the PSRAM case.

Pin constants updated 2026-11-24 to match `HARDWARE_REVIEW.md`: the C5 UART is on
GP24/GP25 and the ready-for-frame input on GP16. No behaviour changed; neither is
used by the code yet.

### Bench gate before board commit

Hardware: a Pico 2 (radio unused) wired over SPI to an ESP32-C5 devkit. The Pico 2
header does not expose GP23–GP25 or GP29, so the bench build needs its own pin set for
the C5 link. The C5 bridge firmware (`firmware/esp32c5_bridge/`) does not exist yet and
is the prerequisite. Its uplink half does exist: `firmware/lib/minimap_transport_esp_wifi`
(the ESP32-S3 tetra node's Wi-Fi and HTTP publisher) was written to be linked by the
bridge unchanged, so the new work is the SPI-slave side.

Reuse the capacity bench as-is: the synthetic audio source (already advertises a
5-sensor planar ring), `scripts/bench/mmb3_capacity_sink.py` for bit-exact gap
detection, and `scripts/bench/pico_capacity_run.py` as the driver.

| Step | Measure | Pass |
|---|---|---|
| Raw SPI link, saturating, at 20 and 40 MHz | Mbit/s RP2350 → C5, CRC errors | ≥ 1.5× the highest payload you intend to ship |
| Raw C5 TCP, saturating, 5 GHz and 2.4 GHz | Mbit/s, worst stall | ≥ 1.5× payload; record the worst stall |
| End to end, 5 × 48 kHz, 30 min, BLE scan on | Frames lost, queue high-water | 0 lost; high-water < 50 % |
| End to end, 5 × 96 kHz | Same | Decides whether 96 kHz streaming is offered |
| End to end, 5 × 192 kHz | Same | Decides whether ultrasonic streaming is offered |
| AP forced off channel mid-run | Frames lost | 0 lost with PSRAM-sized queue |
| Field-range RSSI (−65 to −75 dBm) | All of the above | The near-AP case is not sufficient |

## 4. Ultrasonic self-localization buzzer

**Verdict: fit the footprint and driver pads, but leave the parts unpopulated.** Don't let
the buzzer drive any design decision. GPS PPS already gives these nodes sub-µs time, so
acoustic clock sync (the phone-mesh use) isn't needed. The remaining job is
centimetre-level node-to-node distances, versus ~1.5–2.5 m from a standalone M10. A fixed
install gets that from a one-time survey (RTK, tape, or averaged GPS), so the buzzer only
pays off for nodes that move often. It also doesn't give heading; the magnetometer does.
The one case for it: other nodes' arrays hearing a chirp get bearings as well as ranges,
so a temporary deployment could self-survey position and heading. That firmware is not
scoped. Populate later if surveying turns out to be the bottleneck. Animals at some sites
hear the band (dogs, bats, insects; most birds don't hear above ~10 kHz).

The notes below apply if it is ever populated.

**Physics.** Atmospheric absorption at 40 kHz is ~1.3 dB/m (worse in humid air). A
piezo at 100+ dB SPL @ 10 cm loses ~26 dB to absorption alone over 20 m, on top of
~46 dB of spherical spreading. Inter-node ranging at 40 kHz beyond ~10–15 m outdoors
is not realistic.

- **Use near-ultrasonic chirps, ~17–22 kHz.** Absorption drops to ~0.3–0.6 dB/m, and
  the band is above most environmental noise and mostly above human/pet annoyance.
  Matched-filter detection buys 20–30 dB of processing gain, so 30–100 m is plausible.
- **Capture at 96 kHz during ranging bursts.** The band fits inside a 48 kHz capture
  but leaves no guard band. The decimator's first stage already produces 96 kHz from
  the 3.072 MHz clock (D3), so a ranging tap needs no clock change. A faster PDM
  clock would lower the mic's shaped noise above 20 kHz, but the next integer option
  is 6.144 MHz, which most MEMS mics do not accept; confirm the chosen mic's
  maximum. Not a requirement for this board spin.
- **Ranging does not need 96 kHz on the uplink.** Run the matched filter on the node
  and send the detections, or buffer the burst and send it afterwards. Only continuous
  96 kHz or 192 kHz streaming (bat-band recording, for example) needs the bandwidth in
  §2.
- **Transducer.** A magnetic buzzer will not do this. Use a piezo with a driver
  (H-bridge or autotransformer boost; piezos need tens of volts peak-to-peak). PWM
  from the RP2350 into the driver is fine.
- **Self-blinding.** The node's own mics will clip during transmission. That is
  acceptable, but mechanically isolate the piezo from the PCB: board-conducted
  vibration rings the MEMS mics well after the chirp ends. Grommet-mount it or put it
  on a pigtail.
- **Mic response above 20 kHz** is dominated by the MEMS resonance peak (often
  +10–20 dB around 20–30 kHz). That helps here, but unit variation is large, so
  calibrate per node.

## 5. Timing, clocking, GPS

The onboard M10Q directly addresses the worst live-test defect (all nodes reporting a
static position, GPS unused).

- **Route M10Q PPS to an RP2350 GPIO** and keep the existing PPS capture path. PPS
  gives disciplined absolute time, and because the PDM clock derives from the same
  oscillator, the mapping from sample index to UTC is known and slowly varying. That is
  the foundation for cross-node TDOA.
- **The oscillator frequency matters more than its stability: use 12.288 MHz.** The PDM
  clock must divide evenly from clk_sys, because a fractional PIO divider jitters the
  edges by ~6.5 ns. From 12.288 MHz, both 122.88 MHz (40 × 3.072) and 147.456 MHz
  (48 × 3.072) are in spec: PLL FBDIV 100 or 120, VCO 1228.8 or 1474.56 MHz, ÷5 ÷2.
  The firmware plan uses 122.88 MHz. 147.456 MHz gives the decimator 20 % more CPU
  from the same part and is a firmware-only choice. From 12.000 MHz the fastest
  in-spec integer path is 76.8 MHz; 153.6 MHz exceeds the 150 MHz maximum.
- **USB boot at 12.288 MHz needs OTP programming.** The bootrom assumes 12 MHz when
  it sets up the USB PLL. To change that, program OTP rows `BOOTSEL_PLL_CFG` and
  `BOOTSEL_XOSC_CFG`, then set `BOOT_FLAGS0.ENABLE_BOOTSEL_NON_DEFAULT_PLL_XOSC_CFG`
  (datasheet §5.2.8.1). 48 MHz is exact from 12.288 MHz with REFDIV 2, FBDIV 125,
  ÷4 ÷4 (VCO 768 MHz). The computed `BOOTSEL_PLL_CFG` value is 0xC87D; it has not
  been tried on hardware.
  - A blank board will not enumerate over USB until this is done. First programming
    goes over SWD, which runs from the ring oscillator and does not depend on the
    crystal. That makes the SWD header a requirement.
  - The board file must define the SDK's PLL constants (`PLL_SYS_*`, `PLL_USB_*`).
    The SDK has defaults only for 12 MHz and stops with `#error` otherwise.
- **The TCXO matters only when GPS is lost.** Sound moves 0.34 mm per µs. While locked,
  PPS corrects the oscillator every second (30 ppm is 30 µs per second, already
  corrected in the timestamp), so a TCXO adds nothing. In holdover the learned frequency
  removes the fixed offset, and what remains is temperature drift since lock was lost:
  after 10 min that is ~600 µs (~20 cm) for an ordinary crystal versus ~5–10 cm for a
  TCXO. Indoors on NTP neither helps (ms-level jitter dominates). The TCXO is about $1
  more.
- **Decision (2026-11-24): dual footprint, crystal fitted, TCXO optional.** Fit the
  TCXO on builds where GPS-denied operation is a goal or the enclosure sits in sun.
  - The TCXO must have a CMOS output at 3.3 V. XIN needs at least 0.65 × IOVDD high
    and at most 0.35 × IOVDD low (datasheet Table 1686). A clipped-sine TCXO, the
    common cheap kind, does not meet that without a buffer.
  - Raspberry Pi has validated only one crystal, a 12 MHz Abracon ABM8-272-T3. The
    12.288 MHz crystal needs its own start-up check across temperature.
  - Firmware: `kHoldoverDriftUncertaintyPpm` in the planar config is 0.1, the TCXO
    figure. A crystal build needs the tetra's 1.0. This is not yet build-selectable.
- **M10Q RF hygiene.** The real aggressors at 1575 MHz are the C5 radio, the DC-DC
  switchers and the RP2350 QSPI edges. Give the GPS antenna a ground-plane keepout,
  put the M10Q on the board edge opposite the C5, and consider a SAW + LNA antenna.
- **GPS baud.** The bare M10Q default is 38400; bake that in. The two tetra boards in
  service differ (07b5 at 38400, 1a15 at 9600), which already costs a per-board build.
- **Two timing defects found on the bench carry over** because the planar shares the
  runtime library:
  - The PPS capture enabled its interrupt before its state was set, causing a
    watchdog reset loop at GPS lock. Fixed in commit `57cd389`; the planar inherits
    the fix.
  - Without a GPS fix, NTP re-anchoring steps timestamps by ~21 ms. Still open, and a
    real TDOA defect for any node running indoors.

## 6. Additional features worth adding

Roughly in order of value:

- **PSRAM.** Promoted from "reserve the pin" to "populate" by the bench (§2).
- **IMU + magnetometer** (ISM330 + LIS2MDL, or a BNO085). DOA is measured in the array
  frame, so north-referenced yaw and tilt remove the largest deployment error in a
  multi-node TDOA system, for a $2–4 part. Keep it away from any buzzer magnet.
- **microSD or QSPI NAND for local raw capture.** The calibration-capture harness
  wants all-node raw bundles; capturing 1.92 MB/s locally makes full-rate PDM archival
  possible and removes Wi-Fi from ground-truth runs. No complete hardware-SPI pin
  group is left free in the pin map, so this would run on a PIO SPI over spare pins.
- **Barometer** (BMP390 / LPS22). Relative altitude between nodes, and with the SHT45,
  full speed-of-sound correction inputs.
- **SHT45 thermal isolation.** Slot the PCB around it and keep it away from the C5 and
  the buck converters, or the speed-of-sound correction is biased by 2–5 °C of
  self-heating.
- **Power path.** Consider PoE (802.3af) or a wide-input buck tolerant of passive PoE.
  USB-C for the bench.
- **Bring-up and serviceability.** An SWD header or Tag-Connect (required, §5), the
  C5's USB pins on test pads, the C5 UART on a header, a user button, an RGB status
  LED, and test points on the PDM clock and data lines.
- **Supply-voltage sense.** Moving the C5 UART frees GP28/GP29, which are ADC inputs.
- **Radio reset.** The RP2350 already controls C5 EN for flashing; the same line
  reboots the radio when it hangs.

## 7. Remaining hardware gotchas

- **RP2350 erratum E9 (GPIO pull-down latch).** On A2-stepping silicon, inputs with
  internal pull-downs can hold near 2.2 V. It is fixed from A3, and A4 has the same
  pads. The RP2354 launched with A4 and Raspberry Pi lists other steppings as
  end-of-life, but no document states the RP2354 stepping outright, so read it from
  the top marking on received parts. Keep 8.2 kΩ pull-downs on the PDM data inputs
  either way: the lines float for part of every clock period, and 8.2 kΩ is also
  the A2 workaround.
- **RP2350 UART pin functions.** GP12/13 and GP28/29 are both UART0. The earlier
  pin map put the GPS on one pair and the C5 on the other, labelled UART1. The C5
  UART is now on GP24/GP25, which is UART1.
- **RP2350 pins during reset.** GPIOs are high-impedance with a weak pull-down until
  firmware runs. Nets that must hold a level through reset need external resistors:
  the PSRAM chip select, the C5 boot strap, the SPI chip select and EN.
- **RP2354A package.** QFN-60 has fewer GPIOs than the QFN-80 B-variant. The pin
  budget is done in `HARDWARE_REVIEW.md` and leaves seven pins spare. The RP2354B
  exists if later additions overflow it.
- **C5 strapping pins.** The boot-mode strap is GPIO28, sampled at every reset. It
  needs a 10 kΩ pull-up, because the RP2350's reset-state pull-down and the C5's
  internal pull-up are both weak and the C5 could otherwise start in download mode.
  Drive it to "run" at all times, not only at flash time. Leave GPIO27 unloaded (it
  must read high) and put no pull resistors on the other straps (GPIO2, 3, 7, 25,
  26).
- **XIAO ESP32-C5 vs WROOM-1.** The XIAO breaks out very few pins; use the WROOM-1
  for clean UART + SPI + EN + boot routing. For an outdoor enclosure the WROOM-1U
  with an external 2.4/5 GHz antenna is usually worth it.
- **5 GHz and DFS.** On a DFS channel the AP can vacate mid-capture. Prefer non-DFS
  channels (36–48, 149–165) in the site config. This is also one of the stalls the
  queue has to cover (§2).
- **Mic acoustic design.** Bottom-port PDM mics need a drilled port, a gasket and, for
  outdoor use, an acoustic membrane. The membrane attenuates a few dB and rolls off
  ultrasonic response; test it against the chirp band before committing the enclosure.
- **Array geometry.** A planar 5-mic array gives 2D DOA with an up/down mirror
  ambiguity. That is acceptable for a ground-plane picture but loses the elevation the
  tetrahedral provides, which matters for birds and drones overhead. It is one reason
  to keep the tetra as a node type. Half-wavelength at 8 kHz is ~21 mm; do not expect
  unambiguous DOA at the ranging-chirp frequencies (ranging uses time of flight).
- **PDM clock and Wi-Fi bursts.** Keep PDM traces short and away from the C5 antenna
  feed. TX bursts coupling into the high-impedance mic lines is the real risk;
  ground-pour guard the PDM data lines.

---

# Firmware plan — Sirith Planar: 5-Mic PDM Planar Array Node (firmware + backend)

## Context

Add a third node type after the tetrahedral and point nodes: **sirith planar** — 5 PDM MEMS mics in a center-square geometry (4 corners at 25 mm radius + 1 center, coplanar), on an **RP2354A** (RP2350 core, QFN-60, 2 MB in-package flash, no CYW43439). Wi-Fi/BT offloads to an **ESP32-C5** (flashed by the RP2350 over UART via esp-serial-flasher, data over SPI; the SDIO reservation was dropped 2026-11-24) for 5 GHz, to move the radio stacks' RAM off the RP2350, and for headroom above 48 kHz. (The original reason, a CYW43 gSPI bottleneck, was disproved by the 2026-11-23 bench: see §2 of the assessment above.) On-board M10Q GPS (same pins as today) preserves ns-level PPS timestamping. The board is in final design phase — this plan doubles as a hardware-design review.

**User decisions (settled):** (1) refactor the tetrahedral runtime into shared firmware libs; (2) backend (Python + Rust sidecar + light frontend) in scope; (3) CIC decimator fully implemented, not stubbed; (4) ESP32-C5 transport architecture from day one — reusable across node types, real groundwork, iteration expected, stubs clearly marked. No CYW43/lwIP/btstack in planar builds.

**Verified facts that shape the plan:**
- No shared-runtime file includes `node_config.h` (only node mains do); config flows via structs. The lib refactor is pure code motion. Only coupling to break: `NodeRunner` takes `HttpFramePublisher&` concretely (`NodeRunner.h:57`).
- Rust sidecar omni fallback for 5-ch arrays is one gate: `channel_count > 4` at `dsp_worker.rs:717` (reason `"single_sensor_or_non_tetrahedral_array"`). `render_mvdr_n`, SRP-PHAT, sensor-offset plumbing are already N-mic.
- `alias_cutoff_from_positions` (Python + Rust) uses **max** baseline → planar's 50 mm diagonal gives 3.43 kHz, same as tetra. The user requires the narrower 25 mm pairs to raise the usable frequency — this is a deliberate algorithm change (Phase 5), not automatic.
- No half-space / up-down constraint exists anywhere in the backend.
- `foa_geometry_suitable()` doesn't check coplanarity → planar would silently produce a degenerate FOA Z channel.
- Node-type wire values live in 4 places: firmware `NodeProtocol.cpp` (`nodeTypeToWire`/`nodeTypeToBinary`), `minimappr/api/binary_ingest.py:125` tuple, `minimappr-ingest-sidecar/src/envelope.rs:283`, `minimappr/models.py:71`. New: string `"sirith_planar"`, binary code **4**.
- The planar pin table in the tetra `TODO.md` is superseded by `HARDWARE_REVIEW.md`. It is stale on the PDM row (assumed 5 data lines; 2+2+1 needs 3 data + 1 clock), on the ESP UART (GP28/29 is UART0, not UART1) and on the SDIO wiring.

## Key design decisions

- **D1 Library layout** — three pico-sdk INTERFACE libraries: `firmware/lib/minimap_node_runtime` (core: Types, NodeClock, NodeRunner, NodeProtocol, GPS/PPS, sensors, holdover, QoS), `firmware/lib/minimap_transport_cyw43` (WiFiSupport, HttpFramePublisher, NtpClient, NodeControlServer, BLE), `firmware/lib/minimap_transport_espc5` (new). Each node target compiles lib sources with its own `MMPR_NODECFG_*` defines — today's behavior preserved exactly.
- **D2 Clocking** — integer clk_sys ↔ PDM clock ratio (fractional PIO clkdiv dithers edges ~6.5 ns → not studio grade). Bench: clk_sys = 153.6 MHz = 50 × 3.072 MHz from the stock 12 MHz crystal (2.4 % overclock, flagged). Final board: **12.288 MHz** oscillator on a dual footprint (crystal fitted; CMOS-output 2.5 ppm TCXO if GPS-denied holdover matters; assessment §5) → 122.88 MHz = 40 × 3.072 MHz, fully in spec. 147.456 MHz = 48 × 3.072 MHz is also in spec if the decimator needs the CPU. PIO divider = 1; the per-half-period cycle count is already a runtime parameter.
- **D3 CIC architecture** — CIC⁴ R=32 → 96 kHz, then compensated half-band decimate-by-2 → 48 kHz (direct R=64 leaves −10.6 dB droop at 20 kHz; R=32 only −2.6 dB). Bit growth 21 bits → int32 safe. LUT-based polyphase of the boxcar⁴-equivalent FIR (~16 KB LUTs, ~10 M ops/s for 5 ch) — fits core 1, bit-exactly host-testable.
- **D4 Timestamps** — raw DMA bit index → decimated sample index is exact division (÷64); constant filter group delay (~260 µs total) subtracted in `snapshotProducerState()` so published timestamps are acoustic-arrival-time (otherwise planar↔tetra cross-node TDOA carries a systematic bias).
- **D5 Core split** — DMA IRQ + all timestamp/producer state stay on core 0 (PPS binding reads it in IRQ context); core 1 is a pure DSP consumer fed block descriptors over an SPSC ring + SIO doorbell. First multicore use in the codebase.
- **D6 ESP32-C5 link = HTTP POST proxy over SPI** — C5 bridge receives framed requests (endpoint + opaque MMB3 body) and performs the POST itself, returning status. Maps 1:1 onto the existing `beginBinaryStoreForwardPublish/pollPublish` contract, so NodeProtocol/NodeRunner/backend are untouched. Framing `[0xA5][type][seq u16][len u32][payload][crc32]`; types DATA_POST, POST_STATUS, WIFI_CONFIG, LINK_STATUS, TIME_QUERY (future), BT_SCAN_REPORT (future seam). Wiring: SPI0 GP20–23 to the C5's dedicated SPI pins (GPIO2/10/6/7), response-ready C5 GPIO4 → GP11, ready-for-frame C5 GPIO1 → GP16 (routed, not yet used).
- **D6a Link flow control and timeouts (added after the 2026-11-23 bench)** — the bridge bounds bytes in flight at each hop and backpressures the RP2350 (no silent drops); every timeout is longer than the worst recovery of the layer below it; `LINK_STATUS` carries RSSI, channel, retry counts and C5 buffer high-water. Implemented 2026-11-23: DATA_POST carries `postDeadlineMs` (default 3000) and the host waits deadline + SPI transfer + margin (static_assert); POST_STATUS `kEspC5BridgeStatusBusy` triggers a resend of the kept frame; SPI 20 MHz; queue target 1000 ms with the ring budget corrected. Values to be re-derived from the C5 capacity bench.
- **D7 Half-space** — per-node property `half_space: "upper"|"lower"|"none"` on `NodeSpec` (default `"upper"` when node_type is sirith_planar), global default in `config.py`, carried to the sidecar in the node manifest, applied in `srp_phat::grid_from_bounds` using the orientation-rotated array normal.
- **D8 Geometry stays firmware-defined and configurable** — planar `node_config.h` computes 5 offsets from `constexpr float kPlanarArrayRadiusM = 0.025f` (corners (±r/√2, ±r/√2, 0), center origin); backend keeps consuming `sensor_offsets_m` — no new backend geometry constants.

---

## Phase H — Hardware review deliverable (do first; gates the board)

Done: `firmware/nodes/sirith_planar/HARDWARE_REVIEW.md`, revised 2026-11-24. It is the authoritative pin map and board checklist; do not restate pin numbers here. Its items, with the board designer's status tags:

1. **[BLOCKING] PDM pins** — 3 data (GP1–GP3) + 1 clock (GP4), mics wired 2+2+1.
2. **[BLOCKING] PSRAM** — populated; chip select on GP0 with a pull-up.
3. **[BLOCKING] ESP32-C5 UART** — moved to GP24/GP25 (UART1).
4. **[BLOCKING] Clock source** — 12.288 MHz dual footprint, crystal fitted, CMOS TCXO optional.
5. **[BLOCKING] ESP32-C5 link** — SPI on the C5's dedicated pins, boot-strap pull-up, two flow-control lines, USB pads, no SDIO.
6. **[CONFIRM] Erratum E9** — 8.2 kΩ pull-downs on the PDM data lines; read the stepping off received parts.
7. **[CONFIRM] PDM mic timing** — 3.072 MHz in high-performance mode; data valid at the 130–155 ns sample point.
8. **Buzzer** — GP6, footprint only.
9. **[BLOCKING] Programming and bring-up access** — SWD required.
10. Layout, RF, thermal and acoustic notes.
11. Optional additions and the seven spare pins.
12. Flash budget — the planar binary fits in 2 MB; the C5 image is not stored on the RP2350.

## Phase 0 — Shared runtime library refactor (pure motion)

- Move `nodes/sirith_tetrahedral/{src,include/mmpr}` → `firmware/lib/minimap_node_runtime/` (core, incl. `gps_pps_capture.pio`) and `firmware/lib/minimap_transport_cyw43/` (WiFiSupport, HttpFramePublisher, NtpClient, NodeControlServer, BleRssiScanner/BleReportPublisher). `IUplinkTransport` extraction deferred to Phase 3 (own commit; keeps this phase pure motion — `HttpFramePublisher.h` is already lwIP-free via pimpl).
- INTERFACE-library CMakeLists per lib; give `minimap_audio_pico` a proper CMakeLists too. Hoist the node_config grep/forwarding logic from `sirith_tetrahedral/CMakeLists.txt:36–160` into `firmware/lib/cmake/mmpr_nodecfg.cmake` → `mmpr_apply_nodecfg(<target> <node_config_path>)`.
- `node_config.h`, `lwipopts.h`, `tests/host/` stay in the node; fix host-test include paths to the new lib location. `lib/minimap_node_core` (ESP32 point node) untouched.
- **Identity check:** build tetra before/after, diff `arm-none-eabi-nm --defined-only` + section sizes.

Critical files: `firmware/nodes/sirith_tetrahedral/CMakeLists.txt`, everything under its `src/` + `include/mmpr/`, `firmware/nodes/sirith_tetrahedral/tests/host/CMakeLists.txt`.

## Phase 1 — `nodes/sirith_planar` target skeleton

- `firmware/nodes/sirith_planar/CMakeLists.txt`: **`PICO_BOARD pico2`** (not pico2_w — guarantees no cyw43; bench hardware is a Pico 2 W with radio unused). Links `minimap_node_runtime` + `minimap_audio_pico` only. Flag: final board file `firmware/boards/sirith_planar_rp2354a.h` (2 MB flash, 12.288 MHz XOSC, and the SDK's `PLL_SYS_*`/`PLL_USB_*` constants, which have no defaults off 12 MHz) added at board bring-up.
- New `include/node_config.h`: `MMPR_NODECFG_AUDIO_INPUT_MODE=2` (kPdmDirect; drop the `!=2` static_assert), `kNodeIdPrefix "sirith-planar-"`, `kHardwareName "sirith-planar-5pdm-rp2354a"`, geometry from `kPlanarArrayRadiusM` with a documented PDM-deinterleave→channel table (ch0..3 corners, ch4 center), capabilities, full planar pin table (PDM GP1–3/GP4, GPS GP12/13/10, I2C1 GP18/19, LEDs GP26/27, buzzer GP6, ESP UART1 GP24/25 + EN GP14 + BOOT GP15 + response-ready GP11 + ready-for-frame GP16, SPI0 GP20–23), raised `kAudioBufferRamCeiling` (~340–360 KiB, no radio heap), 5-channel static_asserts. Reuses the derived buffer-sizing machinery.
- Firmware `Types.h`: `NodeType::kSirithPlanar`; `NodeProtocol.cpp`: wire `"sirith_planar"`, binary `4`.
- `sirith_planar.cpp` main: tetra main minus WiFi/NTP/BLE/control-server; GPS+PPS+NodeClock fully live; SyntheticAudioSource until Phase 2; uplink = logging null publisher (**stub**, marked) until Phase 3.
- Set clk_sys at boot before PIO init; audit that PPS/holdover math uses `clock_get_hz(clk_sys)`, not a 150 MHz constant.

## Phase 2 — PDM capture + CIC (host-first; full implementation)

- **2a DSP core** (pico-free, host-compilable): `minimap_audio_pico/.../PdmCicDecimator.{h,cpp}` — Stage A: deinterleave 24-bit PIO words (autopush 24 = 4 PDM periods × 6 bits: `in pins,3` sampled on both half-cycles; bit→channel map line0→{ch0,ch1}, line1→{ch2,ch3}, line2→{ch4, discard}) via LUTs. Stage B: CIC⁴ R=32 as LUT-FIR → 96 kHz int32. Stage C: droop-compensated half-band decimate-by-2 (~47 taps, coefficients from checked-in `scripts/gen_pdm_filters.py`) → 48 kHz. Stage D: DC block (fc≈10 Hz), TPDF dither → int16. API: `processRawWords(words, n, out[5], produced)`.
- **2b Host tests** `nodes/sirith_planar/tests/host/` (existing standalone-CMake pattern): double-precision reference decimator + 2nd-order ΔΣ modulator source; assert passband ripple ≤ ±0.1 dB to 20 kHz, alias rejection ≥ 90 dB, group delay == documented constant, deinterleave-map correctness, block-boundary bit-exactness.
- **2c Design doc** `minimap_audio_pico/PDM_DESIGN.md`: studio-grade targets, jitter/integer-divider math, TCXO plan, 2+2+1 sampling-window timing analysis, E9 note, arrival-time timestamp convention.
- **2d PIO + DMA + core 1**: `mmpr_pdm_rx.pio` (side-set clock, 50/40 sys-cycles per period, late-window `in pins,3` twice per period, autopush 24); `PdmPlanarSource.{h,cpp}` implementing `IAudioSource`, pattern-matched to `SirithPicoTdmSource` (DMA ring, core-0 IRQ producer accounting, `snapshotProducerState()` mapping live DMA position → decimated sample index − group delay); core-1 worker (`pico_multicore`): pop descriptor → decimate → write int16 frames into the frame ring with seqlock/slot-sequence discipline (core 1 writes, core 0 consumes).

Template/reference files: `firmware/lib/minimap_audio_pico/src/SirithPicoTdmSource.cpp`, `minimap_node_runtime/src/GpsPpsTimerCapture.cpp` (read-only — do not destabilize recent PPS hardening).

## Phase 3 — ESP32-C5 transport groundwork (reusable; iteration expected)

- **3a** Extract `mmpr/IUplinkTransport.h` (exactly the `HttpFramePublisher` subset NodeRunner uses: begin/poll/inProgress/cancel/backgroundPollCallback/endpoint/linkRssi); `HttpFramePublisher : public IUplinkTransport`; `NodeRunner` takes the interface. Tetra rebuilt + regression-checked.
- **3b** `firmware/lib/minimap_transport_espc5/`: `SpiHostLink` (SPI0 master GP20–23, CS GP21, wake GP11, D6 framing, CRC32, seq/retry — **real**); `EspC5Publisher` (IUplinkTransport, MMB3 body → DATA_POST, POST_STATUS → `PublishResult` — **real**, E2E depends on bridge maturity); `EspFlasher` wrapping esp-serial-flasher (vendored submodule; adapt its Pico port to UART1 GP24/25 + EN GP14 + BOOT GP15 (C5 GPIO28); day-1 scope = download mode, SYNC, chip-ID, app-version check; **image streaming from RP2350 = stub** — 2 MB flash can't hold the C5 image; bench flashing via `scripts/flash_esp_c5.py` or the C5's USB pads). TIME_QUERY NTP-over-C5 and BT_SCAN_REPORT: **stubs**, frame types reserved.
- **3c** `firmware/esp32c5_bridge/`: new ESP-IDF project — SPI slave, 5 GHz Wi-Fi STA, esp_http_client POST proxy, host-wake GPIO, NVS Wi-Fi creds settable over the link. Skeleton with working SPI echo + POST path; hardening iterative.

## Phase 4 — Backend node-type plumbing (independent)

- `minimappr/models.py:71` `NodeType.SIRITH_PLANAR = "sirith_planar"`; `minimappr/api/binary_ingest.py:125` append to decode tuple (code 4); `minimappr-ingest-sidecar/src/envelope.rs:283` `4 => "sirith_planar"` + test; storage node_type is a string column (verify, no migration); frontend node-type label (`minimappr-frontend/src/pages/settings/nodes/`, light touch). Extend a `tests/test_ingest_binary_geo.py`-style test with code 4 + 5-ch descriptor.

## Phase 5 — Backend 5-channel spatial + half-space + aliasing

- **dsp_worker.rs**: replace the `> 4` omni gate (line ~717) with a `MAX_SPATIAL_CHANNELS` const + usable-geometry check; guard the empty `sensor_offsets_for_channel_count` result with a specific fallback reason. Verify N-mic downstream paths (`render_mvdr_n`, SRP pair loops, GCC-PHAT).
- **Half-space (D7)**: `NodeSpec.half_space` + `config.py` default (`localization_planar_half_space`), plumbed via node manifest → `srp_phat.rs::grid_from_bounds` plane-side filter (audit which frame `mic_positions_m` are in before applying); reflect mirror-symmetric solutions into the configured half-space in Python single-node solve (`core/localization.py`), `multi_node_bearing_fusion.py` elevation sign, `localization_uncertainty.py::embed_planar_covariance_m2`. Add `half_space_applied` flag to range projection (Python + Rust) and update `RANGE_PROJECTION_CONTRACT.md`.
- **Aliasing (user requirement)**: add a min-pair-spacing-aware cutoff mode to `alias_cutoff_from_positions` (Python `spatial_audio/geometry.py` + Rust `dsp_math`) so planar's 25 mm pairs yield ~6.9 kHz where per-pair processing permits, keeping max-baseline behavior for tetra unless opted in; audit hardcoded 50 mm/tetra assumptions (comments/docstrings).
- **FOA**: add coplanarity check to `foa_geometry_suitable`; planar emits 2D FOA (Z=0) tagged as such; half-space-synthesized Z documented as deferred.
- Tests: pytest (planar NodeSpec fixture, half-space plumb, coplanar geometry helpers, 5-ch MMB3 ingest E2E) + cargo (grid clamp incl. a 90°-pitched-node fixture, 5-ch dispatch no longer omni, envelope round-trip).

## Phase 6 — Sensors/misc

SHT45 + LIS2MDL + LSM6 + MagAutoOrientation: existing drivers, enable in planar main. LEDs GP26/27: existing pattern. `PiezoBuzzer.{h,cpp}` with `chirp(f_start, f_end, ms)` API — **stub body** (ultrasonic self-localization not built out), pin reserved. PSRAM: `MMPR_NODECFG_PSRAM_CS_PIN` is reserved-but-unset today. The bench promotes this from readiness to a first-spin requirement (assessment §2): fit the part, and move the publish queue into it so the queue covers multi-second radio stalls.

## Verification

- **Host tests**: CIC suite vs reference decimator; existing holdover/QoS suites from new lib paths.
- **Build matrix**: tetra (symbol-diff identical after Phase 0), planar-pico2 (map-file grep asserts zero `cyw43|lwip|btstack` symbols), host tests, `.venv/bin/python -m pytest tests/ --ignore=tests/test_soak_harness.py`, `cargo test` in the sidecar, ESP-IDF bridge build.
- **Bench bring-up** (ordered): skeleton + synthetic audio + live GPS/PPS → 1 PDM mic (logic analyzer: exact jitter-free 3.072 MHz, data-valid window) → 2 mics shared-line → all 5 → sine-sweep spectrum vs host reference → timestamp check via existing `[timing] pps phase stats` log + shared acoustic impulse against a tetra node to bound the group-delay correction → ESP SPI echo → POST proxy against local backend.
- **C5 link capacity bench** (gates the board; assessment §3): Pico 2 + C5 devkit over SPI, synthetic 5-channel source, `scripts/bench/mmb3_capacity_sink.py` + `scripts/bench/pico_capacity_run.py`. Raw SPI and raw TCP ceilings first, then end-to-end at 5 × 48 / 96 / 192 kHz with the BLE scan on, a forced AP channel change, and a field-range RSSI run.
- **Backend E2E**: replay captured planar MMB3 through ingest → sidecar: no omni fallback reason, half-space-clamped SRP, sane bearing vs known source.

## Risks

1. Core-0/core-1 memory ordering in the frame ring (first multicore use) — seqlock discipline, host stress test, timestamp state core-0-only (D5).
2. CIC CPU/RAM estimates — host benchmark early against the *lower* 122.88 MHz target; fallback R=64 + comp FIR.
3. 153.6 MHz bench overclock vs flash timing — SDK overclock guidance, or validate at 76.8 MHz first.
4. ESP32-C5 silicon/IDF maturity — POST-proxy protocol isolates it; bridge also runs on a C6 for bench.
5. Half-space frame confusion (local vs rotated) — explicit frame audit + pitched-node test.
6. Group-delay sign errors → systematic TDOA bias — dual-node impulse test; convention documented in PDM_DESIGN.md.
7. Layer-interaction faults in the new uplink (the class that caused the tetra's ~45 % loss: unbounded in-flight bytes, timeouts shorter than recovery, queue shorter than a stall) — D6a rules + the C5 capacity bench before board commit.
8. Link throughput is unmeasured. Vendor figures put the C5's TCP upload near 20 Mbit/s and a 40 MHz SPI link near 25 Mbit/s raw; 5 × 192 kHz needs 15.36 — measure before promising ultrasonic streaming, and expect it to fail the 1.5× gate.
9. Tetra regression during code motion — nm/symbol diff; no lib file included node_config.h, so risk is low.
10. 12.288 MHz clocking — Raspberry Pi has validated only a 12 MHz crystal, and USB boot needs OTP programming at any other frequency. Mitigations: the dual footprint, a start-up check across temperature, and SWD on every board (assessment §5).
