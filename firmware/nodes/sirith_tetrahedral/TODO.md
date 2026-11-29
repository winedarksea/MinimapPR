# Sirith Tetrahedral Pi Pico 2 W Firmware TODO

## Hardware Profile (Target)
- 4-mic tetrahedral array, regular tetrahedron geometry, 50 mm edge length (40.82 mm height, minus 1.6 mm pcb).
- MEMS mics through ADAU7112 in TDM mode.
- Optional GPS (M10Q-style): TX=`GP12`, RX=`GP13`, PPS=`GP10`.
- I2C: SDA=`GP18`, SCL=`GP19` (LIS2MDLTR + optional LSM6 temp).
- TDM: SDATA=`GP7`, BCLK=`GP8`, WS=`GP9`.
- MK4 is the top mic (expected default TDM slot 3).
- FET (p-channel connected to LED and switchable Vin power header which can be used to send power off board) is `GP26`.
- LED on GP27 is on when GP27 is pulled to ground, the pin is connected to the cathode of the LED (and a 100 ohm resistor is in series).
- Expected channels, MK1 is DATA2 (Right) of i2s1 (TDM2 likely), MK2 is DATA1 (Left) of i2s1 (TDM1 likely), MK3 is DATA2 (Right) of i2s2 (TDM4 likely), MK4 is DATA1 (Left) of i2s2 (TDM3 likely).
- Microphones and ADAU7112 are at 1.8V, talking to the MCU via a TXS0108E level shifter.
- Using the same X/Y/Z as the LIS2MDLTR and LSM6DSV16X, MK3 is (0, 0, 0), MK1 is (0, 50, 0), MK2 is (43.3, 25, 0), MK4 is (21.65, 25, 40.82)
- An optional I2C connection (qwiic) to an SHT45 temperature and humidity sensor board
- Note the Pico 2 W has an erratum 9 on gpio to be aware of. The board also has its own LED wired to WL_GPIO0.

## Phase 1: Project and Build Foundation
- [x] Replace generated demo firmware with Sirith tetra node firmware entrypoint.
- [x] Add local node configuration header for pinout, network, geometry, and feature flags.
- [x] Update CMake target to include required Pico SDK networking/peripheral libraries.
- [x] Ensure debug logging is enabled on a usable stdio transport for bring-up.

## Phase 2: Core Runtime Port (PlatformIO -> Pico SDK)
- [x] Port frame/data model types from `minimap_node_core` to Pico-SDK-compatible C++ (`std::string`, no Arduino deps).
- [x] Port JSON protocol encoder and Base64 frame encoding.
- [x] Port node clock behavior for frame timestamps (monotonic baseline, GPS/NTP hook-ready).
- [x] Port runner loop: capture frame, attach metadata/environmental sample, publish, collect stats.

## Phase 3: Sirith Audio + Peripherals
- [x] Port `SirithPicoTdmSource` to Pico SDK build (PIO-based TDM master receive).
- [x] Keep safe electrical defaults (low drive + slow slew where available on BCLK/WS).
- [x] Implement slot->physical mic mapping + base-plane rotation support.
- [x] Implement optional LIS2MDLTR auto-orientation polling with smoothing/stability logic.
- [x] Implement optional LSM6 temperature telemetry source on I2C.
- [x] Initialize optional GPS UART/PPS pins non-destructively.

## Phase 4: Pico W Networking + Ingest Publish
- [x] Implement Wi-Fi connect/reconnect utilities for Pico W (`cyw43`).
- [x] Implement HTTP POST publisher for `/api/v1/ingest/frame` without Arduino networking stack.
- [x] Support endpoint parsing (`http://host[:port]/path`) with hostname/IP resolution.
- [x] Return publish status + optional response text for diagnostics.

## Phase 5: Bring-Up and Verification
- [x] Build successfully for `pico2_w` in this folder using the Raspberry Pi VS Code CMake flow.
- [x] Verify no compile-time dependency on PlatformIO/Arduino headers.
- [x] Verify runtime loop sequencing (boot, optional peripheral init, Wi-Fi, runner start, loop/publish).
- [x] Document what remains hardware-in-the-loop only (mic/gps/imu/live backend tests).
- [ ] Hardware-in-the-loop: verify live TDM capture from ADAU7112 wiring/slot straps.
- [ ] Hardware-in-the-loop: verify end-to-end POST ingest to a reachable MinimapPR backend.
- [ ] Hardware-in-the-loop: verify optional LIS2MDLTR/LSM6/GPS behavior on real hardware.

## Phase 6: Modularization and Shared Library Reuse
- [x] Split monolithic node implementation into runtime modules (`NodeRunner`, protocol, publisher, clock, Wi-Fi support).
- [x] Reuse upstream shared audio source (`firmware/lib/minimap_audio_pico/src/SirithPicoTdmSource.cpp`) in this build.
- [x] Add generic temperature sensor interface (`ITemperatureSensor`) decoupled from specific IMU chips.
- [x] Adapt generic temperature sensors into node environmental telemetry via `TemperatureEnvironmentalSource`.
- [x] Keep optional LIS2 auto-orientation and GPS setup integrated in thin node entrypoint wiring.
- [x] Update CMake target to compile modular sources and shared audio library source/include paths.

## Phase 7: Front-end fidelity (use-case plan Wave 4, 2026-11-28)
Details: `firmware/README.md` ("Wire sample format and server compatibility"); bench steps in
`docs/use_case_gate_results.md` ("Owner bench checklist").
- [x] MMB3 sections `0x0040 audio_sample_format` and `0x0080 position_fix` (4B), bytes equal the shared
      fixture `tests/fixtures/mmb3_frame_section_parity_cases.json` (`tests/host/test_node_protocol_sections.cpp`).
- [x] Wire mode 1: pcm16 + gain shift + TPDF dither (4C); wire mode 2: packed pcm24le (4D). Build macros
      `MMPR_NODECFG_WIRE_SAMPLE_MODE` / `MMPR_NODECFG_WIRE_GAIN_SHIFT_BITS`; default stays mode 0.
- [x] GPS: double lat/lon, GGA HDOP / satellites / fix quality (`mmpr/NmeaSentenceParse`), baud scan pinned by a host test (4H).
- [ ] Hardware-in-the-loop: mode 1 tone at known SPL + quiet-room floor; mode 2 10 min frame loss at field RSSI + low-byte histogram.
- [ ] Hardware-in-the-loop: 9600-baud carrier board locks; no-fix node shows unplaced; clap at a known bearing with a heading override.
- [ ] Pick the default wire mode after the bench.
- [ ] Enable GST or UBX on the GNSS module so `h_acc_m` is filled (default NMEA gives only HDOP).
- [ ] Heading: confirm the firmware/server yaw sign convention with a known-bearing clap.


## Testing
```bash
conda activate minimappr && export MINIMAPPR_HOST=192.168.8.199 MINIMAPPR_PORT=8080 MINIMAPPR_CLASSIFIER=yamnet MINIMAPPR_BEAMFORMED_CLASSIFICATION_ENABLED=true MINIMAPPR_BIRDNET_TRIGGER_MIN_CONFIDENCE=0.05 && minimappr
```
birdnet_hybrid_production, birdnet_omni_testing
(birdnet_hybrid_production now defaults to coyote-only alert rules unless MINIMAPPR_RULES_CONFIG_PATH is explicitly set)
```
conda activate minimappr && export MINIMAPPR_HOST=192.168.8.199 MINIMAPPR_PORT=8080 MINIMAPPR_RUNTIME_PROFILE=birdnet_hybrid_production && minimappr
```
```
conda activate minimappr && export MINIMAPPR_HOST=192.168.8.165 MINIMAPPR_PORT=8080 MINIMAPPR_INGEST_PORT=8081 MINIMAPPR_RUNTIME_PROFILE=birdnet_hybrid_production MINIMAPPR_INGEST_STORAGE_MODE=journal MINIMAPPR_DIRECT_INGEST_ENABLED=false MINIMAPPR_INGEST_SPOOL_READY_TTL_SECONDS=60 && minimappr
```
cleanup 
```bash
minimappr cleanup full --yes
```
build
```
bash ./scripts/build_frontend.sh
 bash ./scripts/build_rust.sh
```
local dev
```bash
pip uninstall -y minimappr
pip install -e .
```
Running the sidecar indepently
```
# Terminal 2: Rust fast-path sidecar
MINIMAPPR_INGEST_SPOOL_DIR=data/spool ./dist/minimappr-ingest-sidecar
```
Add these to store to disk, necessary for recording:
```
export MINIMAPPR_INGEST_BACKEND=rust
export MINIMAPPR_DIRECT_INGEST_ENABLED=false
export MINIMAPPR_INGEST_STORAGE_MODE=journal
export MINIMAPPR_SIDECAR_MEMORY_ONLY_LIVE_PATH=false
```
undo those
```
unset MINIMAPPR_INGEST_BACKEND
unset MINIMAPPR_DIRECT_INGEST_ENABLED
unset MINIMAPPR_INGEST_STORAGE_MODE
unset MINIMAPPR_SIDECAR_MEMORY_ONLY_LIVE_PATH
```


```
(cut the trace to pin 5, bodge VDD to pin 4, bodge the cap to pin 6).
```

how to read serial
```python
import os, time, select, sys

path = "/dev/cu.usbmodem1101"
fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
end = time.time() + 15

try:
    while time.time() < end:
        r, _, _ = select.select([fd], [], [], 0.25)
        if r:
            data = os.read(fd, 4096)
            if data:
                sys.stdout.write(data.decode("utf-8", "replace"))
                sys.stdout.flush()
finally:
    os.close(fd)
```

Run with Python ingest
```
conda activate minimappr && export MINIMAPPR_HOST=192.168.8.165 MINIMAPPR_PORT=8080 MINIMAPPR_RUNTIME_PROFILE=birdnet_hybrid_production MINIMAPPR_DIRECT_INGEST_ENABLED=true MINIMAPPR_INGEST_PORT=8081 && unset MINIMAPPR_INGEST_STORAGE_MODE MINIMAPPR_INGEST_SPOOL_READY_TTL_SECONDS && minimappr
```

## Notes / Calibration
- Manual base-plane rotation must remain configurable for installation alignment.
- Auto-orientation is optional and should gracefully fall back to manual rotation if unhealthy.
- Design emphasis: safe defaults and non-destructive GPIO behavior.


## Planar Array Proposed Hardware Mapping (SUPERSEDED 2026-11-24)
**Do not use this table.** The authoritative planar pin map is
`firmware/nodes/sirith_planar/HARDWARE_REVIEW.md`. The table below is kept only as
the original proposal. It is wrong on: PDM (now 3 data GP1–GP3 + clock GP4), the ESP
UART (GP28/29 is UART0, not UART1; now GP24/25), the ESP SPI/SDIO wiring (SDIO
dropped; SPI goes to C5 GPIO6/7/2/10), and the TDM rows (tetra only).

Unified Master Pin Mapping Table			
Subsystem	RP2350 / RP2354A Pin	ESP32-C5 Pin (WROOM/Xiao)	Required Hardware & Notes
GPS UART	GP12 (UART0 TX)	-	Connects to GPS RX.
GPS UART	GP13 (UART0 RX)	-	Connects to GPS TX.
GPS Time	GP10 (GPIO In)	-	PPS Input. PIO waits on this pin for sync.
I2C1 Bus	GP18 (I2C1 SDA)	-	4.7kΩ Pull-up to 3.3V required.
I2C1 Bus	GP19 (I2C1 SCL)	-	4.7kΩ Pull-up to 3.3V required.
Audio (TDM)	GP7 (SDATA)	-	Maintained from your spec.
Audio (TDM)	GP8 (BCLK)	-	Maintained from your spec.
Audio (TDM)	GP9 (WS / FSYNC)	-	Maintained from your spec.
LEDs	GP26 & GP27	-	Maintained from your spec.
ESP UART	GP28 (UART1 TX)	U0RXD (varies by C5 pkg)	RP2350 flashes ESP. No pull-up needed.
ESP UART	GP29 (UART1 RX)	U0TXD (varies by C5 pkg)	RP2350 reads ESP. No pull-up needed.
ESP Control	GP14 (GPIO Out)	EN / CHIP_PU	10kΩ Pull-up to 3.3V, and 0.1µF Cap to GND.
ESP Boot	GP15 (GPIO Out)	BOOT (often GPIO28)	Pull low during EN reset to flash ESP32.
ESP IRQ	GP11 (GPIO In)	GPIO 4 (or any free)	Host Wake IRQ. ESP triggers this to flag data.
ESP SDIO	GP16 (PIO Out)	SDIO CLK (GPIO 9)	22Ω Series Resistor placed near RP2350.
ESP SDIO	GP17 (PIO In/Out)	SDIO CMD (GPIO 10)	10kΩ Pull-up to 3.3V.
ESP SPI/SDIO	GP20 (SPI0 RX)	DAT0 / MISO (GPIO 8)	10kΩ Pull-up to 3.3V. (Contiguous PIO Bit 0)
ESP SPI/SDIO	GP21 (SPI0 CSn)	DAT1 / CS (GPIO 7)	10kΩ Pull-up to 3.3V. (Contiguous PIO Bit 1)
ESP SPI/SDIO	GP22 (SPI0 SCK)	DAT2 / SCK (GPIO 14)	10kΩ Pull-up to 3.3V. (Contiguous PIO Bit 2)
ESP SPI/SDIO	GP23 (SPI0 TX)	DAT3 / MOSI (GPIO 13)	10kΩ Pull-up to 3.3V. (Contiguous PIO Bit 3)
PDM Array	GP0 – GP4	-	Reserved perfectly contiguous for PIO in pins, 5
PDM Clock	GP5	-	Reserved for PIO PDM clock generation.
