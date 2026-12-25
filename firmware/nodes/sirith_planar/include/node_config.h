#pragma once

#include <cstdint>

#include "mmpr/EspC5Frame.h"
#include "mmpr/NodeConfigWireSampleMode.h"
#include "mmpr/PdmPlanarSource.h"
#include "mmpr/Types.h"

// ============================================================================
// sirith_planar node configuration — 5-mic PDM planar array on RP2354A
// ============================================================================
// Center-square geometry: 4 corner mics at a 25 mm radius + 1 center mic,
// coplanar (all z = 0). Captured over PDM (3 data lines, 2+2+1 sharing) and
// decimated on core 1 (see PdmCicDecimator, Phase 2). No CYW43/lwIP/btstack in
// this build — Wi-Fi is offloaded to an ESP32-C5 (Phase 3). This header is only
// included by the node main + CMakeLists; the shared runtime never sees it.

namespace nodecfg {

// --- Audio input mode ---
enum class AudioInputMode : uint8_t {
  kTdm4Mic = 0,     // 4-mic TDM array (ADAU7112) — tetra
  kI2sMono = 1,     // single-channel I2S mic
  kPdmDirect = 2,   // 5-mic PDM planar array (this node)
  kSynthetic = 3,   // no hardware, synthetic/simulated audio
};

// Planar defaults to PDM direct. The skeleton (Phase 1) still boots on synthetic
// audio until PdmPlanarSource lands (Phase 2); flip to 3 for bench bring-up
// without PDM hardware.
#ifndef MMPR_NODECFG_AUDIO_INPUT_MODE
#define MMPR_NODECFG_AUDIO_INPUT_MODE 2  // 2=PDM 5-mic planar, 3=synthetic
#endif

// --- Ingest/backend server ---
#ifndef MMPR_NODECFG_SERVER_BASE_URL
#define MMPR_NODECFG_SERVER_BASE_URL "http://192.168.8.165:8081"
#endif

// --- GPS UART baud rate ---
// First rate tried at boot: bare u-blox M10Q default is 38400; 9600 for the
// SparkFun carrier board. Until valid NMEA arrives NmeaGpsSource cycles
// [this, 38400, 9600, 115200] every kGpsBaudScanIntervalMs
// (mmpr/GpsBaudScanSchedule.h), so a mismatch only delays lock.
static constexpr uint32_t kGpsUartBaud = 38400;

// ============================================================================
// Audio input — tunables
// ============================================================================

enum class AudioSerialSampleEdge : uint8_t { kRising = 0, kFalling = 1 };
enum class AudioDataPinBias : uint8_t { kDisabled = 0, kPullDown = 1 };

#ifndef MMPR_NODECFG_GPS_PPS_PIN
#define MMPR_NODECFG_GPS_PPS_PIN 10
#endif

// Planar runs full-band: 48 kHz output from the CIC/half-band chain.
#ifndef MMPR_NODECFG_AUDIO_SAMPLE_RATE_HZ
#define MMPR_NODECFG_AUDIO_SAMPLE_RATE_HZ 48000
#endif

#ifndef MMPR_NODECFG_AUDIO_CHANNELS
#define MMPR_NODECFG_AUDIO_CHANNELS 5
#endif

#ifndef MMPR_NODECFG_AUDIO_FRAME_SAMPLES
#define MMPR_NODECFG_AUDIO_FRAME_SAMPLES 512
#endif

#ifndef MMPR_NODECFG_PUBLISH_BATCH_BYTE_BUDGET
#define MMPR_NODECFG_PUBLISH_BATCH_BYTE_BUDGET 20480
#endif

#ifndef MMPR_NODECFG_USE_PUBLISH_BATCH_BYTE_BUDGET
#define MMPR_NODECFG_USE_PUBLISH_BATCH_BYTE_BUDGET 0
#endif

// No BLE in the planar build (radio is off-board on the ESP32-C5). The nodecfg
// CMake helper greps this value, so it must be present.
#ifndef MMPR_ENABLE_BLE_SCAN
#define MMPR_ENABLE_BLE_SCAN 0
#endif

static constexpr AudioInputMode kAudioInputMode = (MMPR_NODECFG_AUDIO_INPUT_MODE == 3)
    ? AudioInputMode::kSynthetic
    : AudioInputMode::kPdmDirect;
static constexpr bool kUsePdmAudio = kAudioInputMode == AudioInputMode::kPdmDirect;
static constexpr bool kUseSyntheticAudio = kAudioInputMode == AudioInputMode::kSynthetic;

// --- Wire sample format (MMPR_NODECFG_WIRE_SAMPLE_MODE, see NodeConfigWireSampleMode.h) ---
// Default 0 = legacy pcm16. The PDM decimator already applies its own TPDF
// dither and emits pcm16, so mode 1 does not apply here; mode 2 only widens the
// decimator's pcm16 into pcm24 containers (an uplink-rate test, no extra floor).
static constexpr mmpr::WireAudioSampleFormat kWireAudioSampleFormat = mmpr::kNodeConfigWireAudioSampleFormat;
static constexpr size_t kWireBytesPerSample = kWireAudioSampleFormat.bytesPerSample();

// ============================================================================
// Physical microphone geometry — center-square planar array, metres.
// ============================================================================
// Firmware-defined and configurable (backend consumes sensor_offsets_m; no new
// backend geometry constants). Corners sit on a circle of radius r at 45° steps
// so the square's side is r*sqrt(2); the center mic is at the origin. All z = 0
// (coplanar) — the backend applies the up/down half-space constraint (D7).
static constexpr float kPlanarArrayRadiusM = 0.025f;  // 25 mm corner radius

// r / sqrt(2)
static constexpr float kPlanarCornerXY = kPlanarArrayRadiusM * 0.70710678118654752440f;

// Deinterleave → output channel map (documented for PdmPlanarSource, Phase 2):
//   PDM DATA0 (GP1): rising→ch0, falling→ch1   (two corner mics)
//   PDM DATA1 (GP2): rising→ch2, falling→ch3   (two corner mics)
//   PDM DATA2 (GP3): rising→ch4, falling→discard (center mic)
// Output channel order: ch0..ch3 = corners (NE, NW, SW, SE), ch4 = center.
static constexpr uint8_t kPlanarChannelCount = 5;
static constexpr mmpr::Vec3 kPlanarSensorOffsetsM[kPlanarChannelCount] = {
    { kPlanarCornerXY,  kPlanarCornerXY, 0.0f},  // ch0 corner NE
    {-kPlanarCornerXY,  kPlanarCornerXY, 0.0f},  // ch1 corner NW
    {-kPlanarCornerXY, -kPlanarCornerXY, 0.0f},  // ch2 corner SW
    { kPlanarCornerXY, -kPlanarCornerXY, 0.0f},  // ch3 corner SE
    { 0.0f,            0.0f,            0.0f},    // ch4 center
};

// ============================================================================
// Dynamic buffer sizing (reused from the tetra derivation machinery)
// ============================================================================
namespace detail {
constexpr uint32_t ceilDivU32(uint64_t num, uint64_t den) {
  return den == 0 ? 0u : static_cast<uint32_t>((num + den - 1ull) / den);
}
constexpr uint32_t clampU32(uint32_t value, uint32_t lo, uint32_t hi) {
  return value < lo ? lo : (value > hi ? hi : value);
}
constexpr size_t clampSize(size_t value, size_t lo, size_t hi) {
  return value < lo ? lo : (value > hi ? hi : value);
}
}

// Output frame ring between the core-1 decimator and the main loop. It only
// has to cover main-loop latency (incl. the blocking SPI send of one batch);
// the publish queue below absorbs radio stalls. The tetra TDM ring peaked at
// 2 frames (~20 ms) on the 2026-11-23 bench, so 100 ms is ~5x margin and the
// RAM goes to the queue instead.
static constexpr uint32_t kTargetRingMs = 100;
// Publish-side jitter buffer. It must outlast the radio stalls it is meant to
// survive: on the 2026-11-23 Pico bench, 0.6-1.2 s stalls on a busy 2.4 GHz
// channel caused all residual loss once the queue was shorter than the stall.
// The RAM ceiling below caps it well short of this target at 48 kHz (~0.55 s);
// PSRAM (kPsramCsPin) is the fix, see the board assessment §2.
#ifndef MMPR_NODECFG_TARGET_QUEUE_MS
#define MMPR_NODECFG_TARGET_QUEUE_MS 1000
#endif
static constexpr uint32_t kTargetQueueMs = MMPR_NODECFG_TARGET_QUEUE_MS;
static constexpr size_t kTargetPublishBytes = 28u * 1024u;
// No CYW43/lwIP/btstack heap in this build, so the audio budget can be larger
// than the tetra's. RP2350 has 520 KiB SRAM; leave headroom for stacks, the
// core-1 DSP scratch/LUTs, and the in-flight DATA_POST frame (one batch).
#ifndef MMPR_NODECFG_AUDIO_BUFFER_RAM_CEILING_KB
#define MMPR_NODECFG_AUDIO_BUFFER_RAM_CEILING_KB 352
#endif
static constexpr size_t kAudioBufferRamCeiling = MMPR_NODECFG_AUDIO_BUFFER_RAM_CEILING_KB * 1024u;

static constexpr uint32_t kDerivSampleRateHz = MMPR_NODECFG_AUDIO_SAMPLE_RATE_HZ;
static constexpr uint32_t kDerivFrameSamples = MMPR_NODECFG_AUDIO_FRAME_SAMPLES;
static constexpr uint32_t kDerivChannels = kPlanarChannelCount;

static constexpr size_t kDerivPacketSlotBytes =
    static_cast<size_t>(kDerivFrameSamples) * kDerivChannels * kWireBytesPerSample;
// pcm24 reads into an int32 frame buffer instead of the legacy int16 one; budget
// only the extra so the legacy derivation is unchanged.
static constexpr size_t kDerivWideFrameBufferExtraBytes = kWireAudioSampleFormat.bitsPerSample == 24
    ? static_cast<size_t>(kDerivFrameSamples) * kDerivChannels * (sizeof(int32_t) - sizeof(int16_t))
    : 0u;
// PdmPlanarSource allocates its output ring as int16 x kPdmMaxChannels, plus a
// fixed raw PDM word ring between the DMA IRQ and core 1. Synthetic mode
// allocates neither. (The tetra's uint32 TDM ring cost was copied here before
// and double-counted the ring, shrinking the queue.)
static constexpr size_t kDerivRingFrameBytes = kUsePdmAudio
    ? static_cast<size_t>(kDerivFrameSamples) * mmpr::kPdmMaxChannels * sizeof(int16_t)
    : 0u;
static constexpr size_t kDerivPdmRawRingBytes = kUsePdmAudio
    ? mmpr::kPdmRawBlockRingSize * mmpr::kPdmRawWordsPerBlock * sizeof(uint32_t)
    : 0u;

static constexpr uint32_t kAudioRingFramesAuto = detail::clampU32(
    detail::ceilDivU32(static_cast<uint64_t>(kDerivSampleRateHz) * kTargetRingMs,
                       1000ull * kDerivFrameSamples),
    8u, 32u);

static constexpr size_t kPublishBatchFramesAuto = detail::clampSize(
    kDerivPacketSlotBytes > 0 ? (kTargetPublishBytes / kDerivPacketSlotBytes) : 1u,
    1u, 16u);
#ifdef MMPR_NODECFG_PUBLISH_BATCH_FRAMES
static constexpr size_t kDerivBatchFrames = MMPR_NODECFG_PUBLISH_BATCH_FRAMES;
#else
static constexpr size_t kDerivBatchFrames = kPublishBatchFramesAuto;
#endif

static constexpr uint32_t kAudioQueueSlotsWant = detail::clampU32(
    detail::ceilDivU32(static_cast<uint64_t>(kDerivSampleRateHz) * kTargetQueueMs,
                       1000ull * kDerivFrameSamples),
    8u, 96u);
static constexpr size_t kDerivRingBytes =
    static_cast<size_t>(kAudioRingFramesAuto) * kDerivRingFrameBytes + kDerivPdmRawRingBytes;
static constexpr size_t kDerivActiveBatchBytes = kDerivBatchFrames * kDerivPacketSlotBytes;
static constexpr size_t kDerivQueueBudgetBytes =
    kAudioBufferRamCeiling > (kDerivRingBytes + kDerivActiveBatchBytes + kDerivWideFrameBufferExtraBytes)
        ? (kAudioBufferRamCeiling - kDerivRingBytes - kDerivActiveBatchBytes - kDerivWideFrameBufferExtraBytes)
        : kDerivPacketSlotBytes;
static constexpr uint32_t kAudioQueueSlotsFit = kDerivPacketSlotBytes > 0
    ? static_cast<uint32_t>(kDerivQueueBudgetBytes / kDerivPacketSlotBytes)
    : kAudioQueueSlotsWant;
static constexpr uint32_t kAudioQueueSlotsAuto = detail::clampU32(
    kAudioQueueSlotsWant < kAudioQueueSlotsFit ? kAudioQueueSlotsWant : kAudioQueueSlotsFit,
    4u, 96u);

#ifdef MMPR_NODECFG_AUDIO_RING_FRAMES
static constexpr uint32_t kAudioRingFrames = MMPR_NODECFG_AUDIO_RING_FRAMES;
#else
static constexpr uint32_t kAudioRingFrames = kAudioRingFramesAuto;
#endif
#ifdef MMPR_NODECFG_AUDIO_QUEUE_SLOTS
static constexpr size_t kAudioQueueSlots = MMPR_NODECFG_AUDIO_QUEUE_SLOTS;
#else
static constexpr size_t kAudioQueueSlots = kAudioQueueSlotsAuto;
#endif
static constexpr size_t kPublishBatchFrames = kDerivBatchFrames;

// ============================================================================
// ESP32-C5 bridge link: SPI rate and the timeout chain
// ============================================================================
// SPI clock to the C5. The old 4 MHz placeholder was barely above the 5 x 48 kHz
// payload (3.84 Mbit/s) and below 96 kHz. 20 MHz is within the RP2350's range
// (clk_peri / 2); the C5 SPI-slave maximum is UNVERIFIED until the bridge
// bench. The static_assert below keeps 2x headroom over the audio payload.
#ifndef MMPR_NODECFG_ESP_SPI_BAUD_HZ
#define MMPR_NODECFG_ESP_SPI_BAUD_HZ 20000000
#endif
static constexpr uint32_t kEspSpiBaudHz = MMPR_NODECFG_ESP_SPI_BAUD_HZ;
static constexpr uint32_t kSpiMinHeadroomOverPayload = 2;

// The bridge's whole budget per POST, sent in every DATA_POST frame. It must
// outlast the C5's own TCP loss recovery: ESP-IDF's lwIP keeps the 250 ms slow
// timer by default, giving the same ~1.5 s RTO floor that broke the tetra when
// its HTTP timeout was 425 ms. Re-derive from the C5 capacity bench.
#ifndef MMPR_NODECFG_BRIDGE_POST_DEADLINE_MS
#define MMPR_NODECFG_BRIDGE_POST_DEADLINE_MS 3000
#endif
static constexpr uint32_t kBridgePostDeadlineMs = MMPR_NODECFG_BRIDGE_POST_DEADLINE_MS;

// Host-side wait for POST_STATUS, per attempt: the bridge deadline, plus the
// SPI transfer of one DATA_POST, plus margin for the status frame. It must
// fire only when the bridge itself is unresponsive, never while it is still
// inside its deadline.
// Allowance for MMB3 headers/descriptors + SPI framing on top of the audio
// bytes; generous because it only lengthens a timeout.
static constexpr size_t kDataPostFramingAllowanceBytes = 4096;
static constexpr uint32_t kBridgeStatusMarginMs = 250;
static constexpr size_t kDataPostMaxFrameBytes =
    kDerivBatchFrames * kDerivPacketSlotBytes + kDataPostFramingAllowanceBytes;
static constexpr uint32_t kDataPostSpiTransferMs = detail::ceilDivU32(
    static_cast<uint64_t>(kDataPostMaxFrameBytes) * 8ull * 1000ull, kEspSpiBaudHz);
#ifdef MMPR_NODECFG_HOST_RESPONSE_TIMEOUT_MS
static constexpr uint32_t kHostResponseTimeoutMs = MMPR_NODECFG_HOST_RESPONSE_TIMEOUT_MS;
#else
static constexpr uint32_t kHostResponseTimeoutMs =
    kBridgePostDeadlineMs + kDataPostSpiTransferMs + kBridgeStatusMarginMs;
#endif

static constexpr uint32_t kPublishBatchMaxRetries = 1;

// Publish-queue depth in audio time.
static constexpr uint32_t kAudioQueueDepthMs = static_cast<uint32_t>(
    (static_cast<uint64_t>(kAudioQueueSlots) * kDerivFrameSamples * 1000ull) / kDerivSampleRateHz);

// How old a batch may get while the link refuses work (Wi-Fi down, connection
// refused). It has to outlast one full timeout plus a full queue, or a batch
// that never got a chance would expire; beyond that it is stale.
static constexpr uint32_t kHeldBatchMaxAgeMs = kHostResponseTimeoutMs + kAudioQueueDepthMs;

// --- Network and backend ---
static constexpr const char* kServerBaseUrl = MMPR_NODECFG_SERVER_BASE_URL;
static constexpr uint32_t kPublishFailureBackoffMs = 0;
static constexpr const char* kIngestPath = "/api/v1/ingest/binary";
static constexpr size_t kPublishBatchByteBudget = MMPR_NODECFG_PUBLISH_BATCH_BYTE_BUDGET;
static constexpr bool kUsePublishBatchByteBudget = MMPR_NODECFG_USE_PUBLISH_BATCH_BYTE_BUDGET == 1;
static constexpr size_t kMaxPacketSamplesPerChannel = MMPR_NODECFG_AUDIO_FRAME_SAMPLES;

// --- Node identity ---
static constexpr const char* kNodeIdPrefix = "sirith-planar-";
static constexpr mmpr::NodeType kNodeType = mmpr::NodeType::kSirithPlanar;
static constexpr bool kNodeHasFallbackGeoPosition = true;
static constexpr float kNodeFallbackLatitudeDeg = 44.98698840878797f;
static constexpr float kNodeFallbackLongitudeDeg = -93.2579197515542f;
static constexpr float kNodeFallbackAltitudeM = 0.0f;

static constexpr const char* kCapabilities[] = {
    "audio",
    "array_localization",
    "planar_half_space",
    "gps_optional",
    "temperature",
    "humidity",
};
static constexpr size_t kCapabilityCount = sizeof(kCapabilities) / sizeof(kCapabilities[0]);

static constexpr const char* kHardwareName = "sirith-planar-5pdm-rp2354a";
static constexpr const mmpr::Vec3* kSensorOffsetsM = kPlanarSensorOffsetsM;
static constexpr size_t kSensorOffsetCount = kPlanarChannelCount;

static constexpr uint32_t kActiveAudioSampleRateHz = kDerivSampleRateHz;
static constexpr uint32_t kActiveAudioFrameSamples = kDerivFrameSamples;
static constexpr uint8_t kActiveAudioChannels = kPlanarChannelCount;

// Installation orientation (world heading, clockwise from +X). Authoritative
// until compass auto-orientation is enabled.
static constexpr float kProvisionedWorldHeadingDeg = 0.0f;

// --- Bring-up mode ---
static constexpr bool kBareBoardValidationMode = false;
static constexpr bool kEnableExternalAudioHardware = !kBareBoardValidationMode;
static constexpr bool kEnableExternalPeripheralBuses = !kBareBoardValidationMode;

// ============================================================================
// Pin map (RP2354A QFN-60) — see HARDWARE_REVIEW.md for the authoritative table.
// ============================================================================
// PSRAM CS (QMI CS1n): GP0, part populated on the first spin with an external
// pull-up (HARDWARE_REVIEW.md item 2); GP8 stays free as the fallback.
static constexpr int kPsramCsPinPrimary = 0;
static constexpr int kPsramCsPinFallback = 8;

// PDM capture: 3 data lines (contiguous PIO `in pins` base) + 1 side-set clock.
static constexpr uint8_t kPdmDataPinBase = 1;   // GP1..GP3 (count 3)
static constexpr uint8_t kPdmDataPinCount = 3;
static constexpr uint8_t kPdmClockPin = 4;      // GP4
// Never use the internal pull-down on PDM inputs (erratum E9 on A2 silicon).
// External 8.2k pull-downs on GP1/GP2/GP3 define the lines while no mic drives.
static constexpr AudioDataPinBias kPdmDataPinBias = AudioDataPinBias::kDisabled;

// Buzzer (piezo driver, PWM) — reserved; stub firmware (Phase 6).
static constexpr uint8_t kBuzzerPwmPin = 6;

// LEDs (existing patterns).
static constexpr uint8_t kLedPin = 26;
static constexpr uint32_t kLedBlinkFrames = 48;
static constexpr uint8_t kActivityLedPin = 27;
static constexpr uint8_t kActivityLedDimPercent = 2;
static constexpr uint32_t kActivityLedPulseMs = 40;

// GPS (M10Q) — same pins as tetra.
static constexpr bool kEnableGpsUart = true;
static constexpr uint32_t kGpsBaudScanIntervalMs = 3000;
static constexpr int kGpsTxPin = 12;
static constexpr int kGpsRxPin = 13;
static constexpr int kGpsPpsPin = MMPR_NODECFG_GPS_PPS_PIN;
static constexpr uint32_t kGpsMissingSentenceTimeoutMs = 5000;
static constexpr uint32_t kGpsStaleFixTimeoutMs = 5000;
static constexpr const char* kGpsSignalStatus = "missing";
static constexpr const char* kGpsPositionSource = "fallback_static";

// I2C1 (SHT45 + IMU/mag). Phase 6: these drivers already exist (shared with
// tetra) and are enabled here; heading is measured/logged but not yet used to
// rotate the planar array geometry (kProvisionedWorldHeadingDeg stays
// authoritative — see comment above).
static constexpr bool kEnableCompassAutoOrientation = true;
static constexpr bool kEnableImuTemperature = true;
static constexpr int kI2cSdaPin = 18;
static constexpr int kI2cSclPin = 19;
static constexpr uint32_t kI2cBaudHz = 400000;

static constexpr uint8_t kCompassI2cAddress7Bit = 0x1E;
static constexpr uint8_t kCompassOdrBits = 2;
static constexpr bool kCompassEnableTempComp = true;
static constexpr bool kCompassEnableLpf = true;
static constexpr bool kCompassEnableOffsetCancel = true;
static constexpr float kCompassHardIronX = 0.0f;
static constexpr float kCompassHardIronY = 0.0f;
static constexpr float kCompassHardIronZ = 0.0f;
static constexpr uint32_t kCompassSampleIntervalMs = 200;
static constexpr float kCompassHeadingOffsetDeg = 0.0f;
static constexpr float kCompassMinFieldMagnitude = 50.0f;
static constexpr uint16_t kCompassStableSamplesRequired = 18;
static constexpr float kCompassKalmanQ = 0.001f;
static constexpr float kCompassKalmanR = 4.0f;
static constexpr float kCompassKalmanInitP = 400.0f;

static constexpr uint8_t kImuI2cAddressPrimary7Bit = 0x6A;
static constexpr uint8_t kImuI2cAddressSecondary7Bit = 0x6B;
static constexpr uint32_t kImuTemperatureSampleIntervalMs = 2000;

static constexpr bool kEnableSht45Environment = true;
static constexpr uint8_t kSht4xI2cAddress7Bit = 0x44;
static constexpr uint32_t kSht4xSampleIntervalMs = 2000;

// ESP32-C5 link pins (transport groundwork lands in Phase 3). The UART must be
// UART1: GP28/29 (the earlier assignment) is UART0, which the GPS already uses
// on GP12/13. The C5 side uses its dedicated SPI pins; SDIO is not wired.
static constexpr uint8_t kEspUartTxPin = 24;   // UART1 TX -> C5 GPIO12 (U0RXD)
static constexpr uint8_t kEspUartRxPin = 25;   // UART1 RX <- C5 GPIO11 (U0TXD)
static constexpr uint8_t kEspEnablePin = 14;   // EN / CHIP_PU
static constexpr uint8_t kEspBootPin = 15;     // C5 GPIO28 boot strap: low = download, else high
static constexpr uint8_t kEspHostWakePin = 11; // <- C5 GPIO4, response ready
static constexpr uint8_t kEspReadyPin = 16;    // <- C5 GPIO1, ready for the next frame (routed, unused)
static constexpr uint8_t kEspSpiRxPin = 20;    // SPI0 RX (MISO) <- C5 GPIO2
static constexpr uint8_t kEspSpiCsPin = 21;    // SPI0 CSn -> C5 GPIO10
static constexpr uint8_t kEspSpiSckPin = 22;   // SPI0 SCK -> C5 GPIO6
static constexpr uint8_t kEspSpiTxPin = 23;    // SPI0 TX (MOSI) -> C5 GPIO7

// PSRAM readiness: reserved-but-unset. Setting this to a valid CS pin (see
// kPsramCsPin*) and expanding the ring ceiling is the one-constant path to a
// larger capture buffer once PSRAM is populated.
#ifndef MMPR_NODECFG_PSRAM_CS_PIN
#define MMPR_NODECFG_PSRAM_CS_PIN (-1)
#endif
static constexpr int kPsramCsPin = MMPR_NODECFG_PSRAM_CS_PIN;

// --- Time sync ---
// NTP-over-C5 is a Phase 3 stub; disabled for the skeleton (GPS/PPS disciplines
// the clock).
static constexpr bool kEnableNtpSync = false;
static constexpr const char* kNtpServer = "pool.ntp.org";
static constexpr long kGmtOffsetSeconds = 0;
static constexpr int kDaylightOffsetSeconds = 0;

// --- GPS holdover / crystal frequency model ---
// The board has a dual footprint: a 12.288 MHz crystal by default, a 2.5 ppm
// CMOS TCXO as the option. 0.1 ppm below is the TCXO figure; a crystal build
// needs the tetra's 1.0. Not yet build-selectable; bench-characterise both.
static constexpr bool kEnableHoldoverTempComp = false;
static constexpr double kHoldoverDriftUncertaintyPpm = 0.1;   // TCXO; crystal: 1.0
static constexpr uint64_t kHoldoverErrorBudgetNs = 60000ULL;
static constexpr uint64_t kHoldoverMaxAgeUs = 900000000ULL;

#ifndef MMPR_NODECFG_ENABLE_CLOCK_HOLDOVER_MAINTENANCE
#define MMPR_NODECFG_ENABLE_CLOCK_HOLDOVER_MAINTENANCE 1
#endif
static constexpr bool kEnableClockHoldoverMaintenance =
    MMPR_NODECFG_ENABLE_CLOCK_HOLDOVER_MAINTENANCE == 1;

// --- Runtime logging ---
static constexpr uint32_t kLogEveryFrames = 100;

// ============================================================================
// Validation (static_asserts)
// ============================================================================
static_assert(
    MMPR_NODECFG_AUDIO_INPUT_MODE == 2 || MMPR_NODECFG_AUDIO_INPUT_MODE == 3,
    "sirith_planar supports MMPR_NODECFG_AUDIO_INPUT_MODE 2 (PDM 5-mic) or 3 (synthetic)");
static_assert(kPlanarChannelCount == 5, "planar array is 5 channels (4 corners + center)");
static_assert(kActiveAudioChannels == 5, "planar active channels must be 5");
static_assert(kSensorOffsetCount == 5, "planar sensor offsets must be 5");
static_assert(MMPR_NODECFG_AUDIO_CHANNELS == 5, "planar audio channels must be 5");
static_assert(kActiveAudioSampleRateHz >= 12000 && kActiveAudioSampleRateHz <= 96000,
    "audio sample rate must be 12-96 kHz");
static_assert(kActiveAudioFrameSamples > 0 && kActiveAudioFrameSamples <= 4096,
    "audio frame samples out of supported range");
static_assert(kAudioRingFrames > 0 && kAudioRingFrames <= 32, "audio ring frames must be 1-32");
static_assert(kAudioQueueSlots > 0 && kAudioQueueSlots <= 96, "audio queue slots must be 1-96");
static_assert(kPublishBatchFrames > 0 && kPublishBatchFrames <= 16, "publish batch frames must be 1-16");
static_assert(kPdmDataPinCount == 3, "planar PDM uses 3 data lines (2+2+1 sharing)");
static_assert(
    kWireAudioSampleFormat.gainShiftBits == 0 && !kWireAudioSampleFormat.tpdfDither(),
    "sirith_planar is pcm16-native (PDM decimator / synthetic): wire mode 1 and gain shift do not apply");
static_assert(
    static_cast<size_t>(kAudioRingFrames) * kDerivRingFrameBytes + kDerivPdmRawRingBytes +
            kDerivWideFrameBufferExtraBytes +
            kDerivPacketSlotBytes * (kAudioQueueSlots + kPublishBatchFrames) <=
        kAudioBufferRamCeiling,
    "audio ring + queue + active batch budget exceeds kAudioBufferRamCeiling");
static_assert(static_cast<uint64_t>(kEspSpiBaudHz) >=
                  static_cast<uint64_t>(kActiveAudioSampleRateHz) * kActiveAudioChannels *
                      static_cast<uint64_t>(kWireAudioSampleFormat.bitsPerSample) *
                      kSpiMinHeadroomOverPayload,
    "ESP32-C5 SPI clock gives < 2x headroom over the audio payload");
static_assert(kHostResponseTimeoutMs >
                  kBridgePostDeadlineMs + kDataPostSpiTransferMs + mmpr::kEspC5MinHostTimeoutMarginMs,
    "host response timeout must outlast the bridge POST deadline plus the SPI transfer; "
    "a shorter host timeout recreates the tetra abort/retry spiral");

}  // namespace nodecfg
