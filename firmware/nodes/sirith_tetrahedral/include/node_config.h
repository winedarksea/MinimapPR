#pragma once

#include <cstdint>

#include "mmpr/NodeConfigWireSampleMode.h"
#include "mmpr/Types.h"

namespace nodecfg {

// ============================================================================
// Frequently edited settings
// ============================================================================

// --- Audio input mode ---
// Selects which capture path the board uses; see AudioInputMode values below.
enum class AudioInputMode : uint8_t {
  kTdm4Mic = 0,     // 4-mic TDM array (ADAU7112)
  kI2sMono = 1,     // single-channel I2S mic
  kPdmDirect = 2,   // reserved for future PDM hardware, not implemented
  kSynthetic = 3,   // no hardware, synthetic/simulated audio
};

#ifndef MMPR_NODECFG_AUDIO_INPUT_MODE
#define MMPR_NODECFG_AUDIO_INPUT_MODE 0  // 0=TDM 4-mic, 1=I2S mono, 2=reserved, 3=synthetic
#endif

// --- Ingest/backend server ---
// Full base URL including scheme, host, and port. This must point at the
// ingest API, which defaults to running on port 8081
#ifndef MMPR_NODECFG_SERVER_BASE_URL
#define MMPR_NODECFG_SERVER_BASE_URL "http://192.168.8.103:8081"
#endif

// Wi-Fi credentials come from the gitignored firmware/local_config/wifi_credentials.h
// so they never land in git (template: wifi_credentials.example.h beside it).
#if !__has_include("wifi_credentials.h")
#error "Missing firmware/local_config/wifi_credentials.h: copy wifi_credentials.example.h there and fill in your network"
#endif
#include "wifi_credentials.h"
static constexpr const char* kWifiSsid = MMPR_WIFI_SSID;
static constexpr const char* kWifiPassword = MMPR_WIFI_PASSWORD;

// --- GPS UART baud rate ---
// First rate tried at boot: 38400 for a bare u-blox M10Q, 9600 for the
// SparkFun carrier board. A mismatch no longer leaves GPS missing: until valid
// NMEA arrives, NmeaGpsSource cycles [this, 38400, 9600, 115200] every
// kGpsBaudScanIntervalMs (mmpr/GpsBaudScanSchedule.h). Matching it only saves
// a few seconds of lock time.
static constexpr uint32_t kGpsUartBaud = 38400;

// ============================================================================
// Audio input — remaining tunables
// ============================================================================

enum class I2sMonoChannelSide : uint8_t {
  kLeft = 0,
  kRight = 1,
};

enum class AudioSerialSampleEdge : uint8_t {
  kRising = 0,
  kFalling = 1,
};

enum class AudioDataPinBias : uint8_t {
  kDisabled = 0,
  kPullDown = 1,
};

#ifndef MMPR_NODECFG_I2S_MONO_CHANNEL_SIDE
#define MMPR_NODECFG_I2S_MONO_CHANNEL_SIDE 0
#endif

#ifndef MMPR_NODECFG_I2S_MONO_SAMPLE_EDGE
#define MMPR_NODECFG_I2S_MONO_SAMPLE_EDGE 0
#endif

#ifndef MMPR_NODECFG_I2S_MONO_CAPTURE_BIT_OFFSET
#define MMPR_NODECFG_I2S_MONO_CAPTURE_BIT_OFFSET 0
#endif

#ifndef MMPR_NODECFG_I2S_MONO_DATA_PIN_BIAS
#define MMPR_NODECFG_I2S_MONO_DATA_PIN_BIAS 0
#endif

#ifndef MMPR_NODECFG_I2S_MONO_ENABLE_WORD_DIAGNOSTICS
#define MMPR_NODECFG_I2S_MONO_ENABLE_WORD_DIAGNOSTICS 0
#endif

#ifndef MMPR_NODECFG_TDM_SAMPLE_EDGE
#define MMPR_NODECFG_TDM_SAMPLE_EDGE 0
#endif

#ifndef MMPR_NODECFG_TDM_CAPTURE_BIT_OFFSET
#define MMPR_NODECFG_TDM_CAPTURE_BIT_OFFSET 1
#endif

#ifndef MMPR_NODECFG_TDM_DATA_PIN_BIAS
#define MMPR_NODECFG_TDM_DATA_PIN_BIAS 1
#endif

#ifndef MMPR_NODECFG_TDM_ENABLE_WORD_DIAGNOSTICS
#define MMPR_NODECFG_TDM_ENABLE_WORD_DIAGNOSTICS 0
#endif

#ifndef MMPR_NODECFG_GPS_PPS_PIN
#define MMPR_NODECFG_GPS_PPS_PIN 10
#endif

// frequency is more radio limited now than memory.
// if losing packets, 32 khz, or perhaps 16 khz, would be a useful test for that condition
#ifndef MMPR_NODECFG_AUDIO_SAMPLE_RATE_HZ
#define MMPR_NODECFG_AUDIO_SAMPLE_RATE_HZ 32000
#endif

#ifndef MMPR_NODECFG_AUDIO_CHANNELS
#define MMPR_NODECFG_AUDIO_CHANNELS 4
#endif

#ifndef MMPR_NODECFG_AUDIO_FRAME_SAMPLES
#define MMPR_NODECFG_AUDIO_FRAME_SAMPLES 512
#endif

// kAudioRingFrames, kAudioQueueSlots, and kPublishBatchFrames are derived at
// compile time from the audio data rate (see "Dynamic buffer sizing" below).
// Define MMPR_NODECFG_AUDIO_RING_FRAMES / _AUDIO_QUEUE_SLOTS /
// _PUBLISH_BATCH_FRAMES (e.g. via -D) only to override the derived defaults.

#ifndef MMPR_NODECFG_PUBLISH_BATCH_BYTE_BUDGET
#define MMPR_NODECFG_PUBLISH_BATCH_BYTE_BUDGET 20480
#endif

#ifndef MMPR_NODECFG_USE_PUBLISH_BATCH_BYTE_BUDGET
#define MMPR_NODECFG_USE_PUBLISH_BATCH_BYTE_BUDGET 0
#endif

#ifndef MMPR_ENABLE_BLE_SCAN
#define MMPR_ENABLE_BLE_SCAN 1
#endif

// BLE scan timing. Units are 0.625 ms each. The scanner is PASSIVE
// it only *listens*, and BLE therefore costs shared-radio RECEIVE time, never a
// TX collision on the audio uplink. Duty = window/interval is the airtime the
// CYW43439 steals from Wi-Fi
// Window must exceed BLE's 0-10 ms advertising jitter to catch reliably, hence >= ~20 ms.
// intermittently -- fine for approximate, slow-updating RSSI triangulation).
// Raise the window (e.g. 0x0030) for snappier coverage at higher airtime cost,
// or lengthen the interval (e.g. 0x0800 = 1280 ms) for an even lighter footprint.
#ifndef MMPR_NODECFG_BLE_SCAN_INTERVAL_UNITS
#define MMPR_NODECFG_BLE_SCAN_INTERVAL_UNITS 0x0400
#endif

#ifndef MMPR_NODECFG_BLE_SCAN_WINDOW_UNITS
#define MMPR_NODECFG_BLE_SCAN_WINDOW_UNITS 0x0020
#endif

#ifndef MMPR_NODECFG_BLE_REPORT_INTERVAL_MS
#define MMPR_NODECFG_BLE_REPORT_INTERVAL_MS 1000
#endif

#ifndef MMPR_NODECFG_BLE_REPORT_MAX_OBSERVATIONS
#define MMPR_NODECFG_BLE_REPORT_MAX_OBSERVATIONS 48
#endif

// BLE remains enabled, but its HTTP reporting is auxiliary traffic. Preserve
// observations while audio is congested and send their newest snapshot once the
// audio publisher has recovered.
#ifndef MMPR_NODECFG_BLE_AUDIO_QUEUE_HIGH_WATER_PACKETS
#define MMPR_NODECFG_BLE_AUDIO_QUEUE_HIGH_WATER_PACKETS 8
#endif

#ifndef MMPR_NODECFG_BLE_AUDIO_QUEUE_LOW_WATER_PACKETS
#define MMPR_NODECFG_BLE_AUDIO_QUEUE_LOW_WATER_PACKETS 3
#endif

#ifndef MMPR_NODECFG_BLE_AUDIO_PACKET_AGE_LIMIT_MS
#define MMPR_NODECFG_BLE_AUDIO_PACKET_AGE_LIMIT_MS 180
#endif

#ifndef MMPR_NODECFG_BLE_AUDIO_RECOVERY_COOLDOWN_MS
#define MMPR_NODECFG_BLE_AUDIO_RECOVERY_COOLDOWN_MS 1500
#endif

#ifndef MMPR_NODECFG_BLE_SERVER_BASE_URL
#define MMPR_NODECFG_BLE_SERVER_BASE_URL "http://192.168.8.103:8080"
#endif

#ifndef MMPR_NODECFG_BLE_INGEST_PATH
#define MMPR_NODECFG_BLE_INGEST_PATH "/api/v1/ingest/ble"
#endif

static constexpr AudioInputMode kAudioInputMode = (MMPR_NODECFG_AUDIO_INPUT_MODE == 3)
    ? AudioInputMode::kSynthetic
    : ((MMPR_NODECFG_AUDIO_INPUT_MODE == 1) ? AudioInputMode::kI2sMono : AudioInputMode::kTdm4Mic);
static constexpr I2sMonoChannelSide kI2sMonoChannelSide = (MMPR_NODECFG_I2S_MONO_CHANNEL_SIDE == 1)
    ? I2sMonoChannelSide::kRight
    : I2sMonoChannelSide::kLeft;
static constexpr AudioSerialSampleEdge kI2sMonoSampleEdge = (MMPR_NODECFG_I2S_MONO_SAMPLE_EDGE == 1)
    ? AudioSerialSampleEdge::kFalling
    : AudioSerialSampleEdge::kRising;
static constexpr int8_t kI2sMonoCaptureBitOffset = MMPR_NODECFG_I2S_MONO_CAPTURE_BIT_OFFSET;
static constexpr AudioDataPinBias kI2sMonoDataPinBias = (MMPR_NODECFG_I2S_MONO_DATA_PIN_BIAS == 1)
    ? AudioDataPinBias::kPullDown
    : AudioDataPinBias::kDisabled;
static constexpr bool kI2sMonoEnableWordDiagnostics = MMPR_NODECFG_I2S_MONO_ENABLE_WORD_DIAGNOSTICS == 1;
static constexpr AudioSerialSampleEdge kTdmSampleEdge = (MMPR_NODECFG_TDM_SAMPLE_EDGE == 1)
    ? AudioSerialSampleEdge::kFalling
    : AudioSerialSampleEdge::kRising;
static constexpr int8_t kTdmCaptureBitOffset = MMPR_NODECFG_TDM_CAPTURE_BIT_OFFSET;
static constexpr AudioDataPinBias kTdmDataPinBias = (MMPR_NODECFG_TDM_DATA_PIN_BIAS == 1)
    ? AudioDataPinBias::kPullDown
    : AudioDataPinBias::kDisabled;
static constexpr bool kTdmEnableWordDiagnostics = MMPR_NODECFG_TDM_ENABLE_WORD_DIAGNOSTICS == 1;
static constexpr bool kUseTdmAudio = kAudioInputMode == AudioInputMode::kTdm4Mic;
static constexpr bool kUseSyntheticAudio = kAudioInputMode == AudioInputMode::kSynthetic;

// --- Wire sample format (MMPR_NODECFG_WIRE_SAMPLE_MODE, see NodeConfigWireSampleMode.h) ---
// Default 0 = legacy pcm16. Modes 1 (pcm16 + gain shift + TPDF dither) and 2
// (packed pcm24le) are selectable per build until the owner benches them.
static constexpr mmpr::WireAudioSampleFormat kWireAudioSampleFormat = mmpr::kNodeConfigWireAudioSampleFormat;
static constexpr size_t kWireBytesPerSample = kWireAudioSampleFormat.bytesPerSample();

// ============================================================================
// Dynamic buffer sizing
// ============================================================================
// The DMA ring, publish queue, publish batch, and HTTP timeout are derived from
// the audio data rate (channels x sample rate x wire bytes/sample) so a higher rate,
// more mics, or the pcm24 wire mode automatically provisions more buffering --
// while always fitting under a
// fixed RAM ceiling on the Pico 2W (RP2350, 520 KiB SRAM; audio budget capped
// well below that to leave room for the CYW43/lwIP heap and stacks).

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

// --- Intent knobs (primary tunables) ---
static constexpr uint32_t kTargetRingMs = 200;             // capture-side DMA absorb window
#ifndef MMPR_NODECFG_TARGET_QUEUE_MS
#define MMPR_NODECFG_TARGET_QUEUE_MS 1000
#endif
// Publish-side jitter buffer. It must outlast a TCP loss-recovery stall (RTO
// floor ~3 * 2 * TCP_TMR_INTERVAL, doubled per lost retransmission) or the
// queue overflows; capped by kAudioBufferRamCeiling and the 96-slot limit.
static constexpr uint32_t kTargetQueueMs = MMPR_NODECFG_TARGET_QUEUE_MS;
static constexpr size_t kTargetPublishBytes = 28u * 1024u; // amortize HTTP overhead per round-trip
// Hard ceiling for ring + queue + active batch on the RP2350's 520 KiB SRAM.
// Reduced when BLE is enabled: the CYW43439 is a shared Wi-Fi/BLE part and
// enabling BLE pulls btstack + HCI buffers into RP2350 SRAM. An over-commit
// surfaces as bad_alloc -> watchdog reboot, so watch heap_free_bytes (now
// populated on RP2350). Bench 2026-11-23: 173-253 KiB was still free at the old
// 240 KiB ceiling; at 360 KiB 43-62 KiB stays free (TDM and synthetic, BLE on
// or off -- BLE off did not free measurably more), so one ceiling serves both.
#ifndef MMPR_NODECFG_AUDIO_BUFFER_RAM_CEILING_KB
#define MMPR_NODECFG_AUDIO_BUFFER_RAM_CEILING_KB 360
#endif
static constexpr size_t kAudioBufferRamCeiling = MMPR_NODECFG_AUDIO_BUFFER_RAM_CEILING_KB * 1024u;
// Measured sustained CYW43439 TCP goodput, BLE scan on, near AP, worst 60 s run
// (docs/pico2w_cyw43_capacity_results.md, Stage 1). Was an unmeasured 1500.
static constexpr uint32_t kAssumedFloorKbitPerSec = 9000;

// --- Raw data-rate inputs (both TDM and I2S-mono capture at this rate/frame) ---
static constexpr uint32_t kDerivSampleRateHz = MMPR_NODECFG_AUDIO_SAMPLE_RATE_HZ;
static constexpr uint32_t kDerivFrameSamples = MMPR_NODECFG_AUDIO_FRAME_SAMPLES;
static constexpr uint32_t kDerivChannels =
    kUseTdmAudio ? 4u
                 : (kUseSyntheticAudio ? static_cast<uint32_t>(MMPR_NODECFG_AUDIO_CHANNELS) : 1u);

static constexpr size_t kDerivPacketSlotBytes =
    static_cast<size_t>(kDerivFrameSamples) * kDerivChannels * kWireBytesPerSample;
// pcm24 reads into an int32 frame buffer instead of the legacy int16 one; budget
// only the extra so the legacy derivation is unchanged.
static constexpr size_t kDerivWideFrameBufferExtraBytes = kWireAudioSampleFormat.bitsPerSample == 24
    ? static_cast<size_t>(kDerivFrameSamples) * kDerivChannels * (sizeof(int32_t) - sizeof(int16_t))
    : 0u;
// Synthetic audio has no DMA ring (SyntheticAudioSource generates on demand and
// the TDM/I2S sources are never begun), so it reserves no ring RAM; that is
// what lets 5-8 synthetic channels fit the budget.
static constexpr size_t kDerivRingFrameBytes = kUseSyntheticAudio
    ? 0u
    : static_cast<size_t>(kDerivFrameSamples) * kDerivChannels * sizeof(uint32_t);

// Ring frames: capture-side absorb window, clamped to the PIO ring limit [8, 32].
static constexpr uint32_t kAudioRingFramesAuto = detail::clampU32(
    detail::ceilDivU32(static_cast<uint64_t>(kDerivSampleRateHz) * kTargetRingMs,
                       1000ull * kDerivFrameSamples),
    8u, 32u);

// Publish batch frames: enough packets to reach the target payload, clamp [1, 16].
static constexpr size_t kPublishBatchFramesAuto = detail::clampSize(
    kDerivPacketSlotBytes > 0 ? (kTargetPublishBytes / kDerivPacketSlotBytes) : 1u,
    1u, 16u);

// Queue slots: publish-side jitter buffer sized by time, then shrunk to fit the
// RAM ceiling after the ring (capture safety) and active batch are reserved.
static constexpr uint32_t kAudioQueueSlotsWant = detail::clampU32(
    detail::ceilDivU32(static_cast<uint64_t>(kDerivSampleRateHz) * kTargetQueueMs,
                       1000ull * kDerivFrameSamples),
    8u, 96u);
static constexpr size_t kDerivRingBytes =
    static_cast<size_t>(kAudioRingFramesAuto) * kDerivRingFrameBytes;
// Budget the batch size that will actually be used, so a -D batch override
// shrinks the queue instead of tripping the RAM static_assert below.
#ifdef MMPR_NODECFG_PUBLISH_BATCH_FRAMES
static constexpr size_t kDerivBatchFrames = MMPR_NODECFG_PUBLISH_BATCH_FRAMES;
#else
static constexpr size_t kDerivBatchFrames = kPublishBatchFramesAuto;
#endif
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

// Queue slots on top of what the RAM ceiling allows, 16 ms each. Every slot comes
// straight out of the 43-62 KiB of heap measured free with BLE on (2026-11-23),
// and at least ~34 KiB must stay free for lwIP/btstack bursts. Raise this only
// after reading heap_free_bytes on /api/v1/stats on real hardware with BLE on;
// a map file cannot show it, because the queue and both stacks use the heap.
#ifndef MMPR_NODECFG_EXTRA_AUDIO_QUEUE_SLOTS
#define MMPR_NODECFG_EXTRA_AUDIO_QUEUE_SLOTS 0
#endif
static constexpr uint32_t kExtraAudioQueueSlots = MMPR_NODECFG_EXTRA_AUDIO_QUEUE_SLOTS;
static constexpr uint32_t kMaxExtraAudioQueueSlots = 6;
static_assert(
    MMPR_NODECFG_EXTRA_AUDIO_QUEUE_SLOTS >= 0 && kExtraAudioQueueSlots <= kMaxExtraAudioQueueSlots,
    "more than 6 extra audio queue slots leaves too little heap for Wi-Fi and BLE");

// HTTP timeout: time to push one batch at the floor goodput, doubled plus a
// setup allowance, but never below kHttpTimeoutFloorMs. A timeout tcp_abort()s
// the connection; set below lwIP's RTO floor (~3 * 2 * TCP_TMR_INTERVAL = 1.5 s
// at the 250 ms default) it turned every unrepaired segment loss into an abort
// + reconnect + queue overflow spiral (the field's ~45 % loss, reproduced on the
// bench 2026-11-23 with the old [150, 850] ms clamp).
static constexpr uint32_t kHttpTimeoutFloorMs = 2000;
static constexpr uint32_t kHttpTimeoutSendMs = static_cast<uint32_t>(
    (static_cast<uint64_t>(kPublishBatchFramesAuto) * kDerivPacketSlotBytes * 8ull) /
    (kAssumedFloorKbitPerSec == 0 ? 1u : kAssumedFloorKbitPerSec));
static constexpr uint32_t kHttpTimeoutMsAuto =
    detail::clampU32(kHttpTimeoutSendMs * 2u + 120u, kHttpTimeoutFloorMs, 4000u);

// Final values: derived by default, overridable via -D for bring-up/bench work.
#ifdef MMPR_NODECFG_AUDIO_RING_FRAMES
static constexpr uint32_t kAudioRingFrames = MMPR_NODECFG_AUDIO_RING_FRAMES;
#else
static constexpr uint32_t kAudioRingFrames = kAudioRingFramesAuto;
#endif
#ifdef MMPR_NODECFG_AUDIO_QUEUE_SLOTS
static constexpr size_t kAudioQueueSlots = MMPR_NODECFG_AUDIO_QUEUE_SLOTS;
// The override is the whole count, so it gets no allowance above the RAM ceiling.
static constexpr size_t kAudioQueueSlotsAboveCeiling = 0;
#else
static constexpr size_t kAudioQueueSlots = kAudioQueueSlotsAuto + kExtraAudioQueueSlots;
static constexpr size_t kAudioQueueSlotsAboveCeiling = kExtraAudioQueueSlots;
#endif
#ifdef MMPR_NODECFG_PUBLISH_BATCH_FRAMES
static constexpr size_t kPublishBatchFrames = MMPR_NODECFG_PUBLISH_BATCH_FRAMES;
#else
static constexpr size_t kPublishBatchFrames = kPublishBatchFramesAuto;
#endif
#ifdef MMPR_NODECFG_HTTP_TIMEOUT_MS
static constexpr uint32_t kHttpTimeoutMs = MMPR_NODECFG_HTTP_TIMEOUT_MS;
#else
static constexpr uint32_t kHttpTimeoutMs = kHttpTimeoutMsAuto;
#endif

// Publish-queue depth in audio time. pcm24 packets are 1.5x larger, so the same
// RAM ceiling buys a shorter queue (tetra TDM: ~910 ms legacy -> ~610 ms pcm24);
// logged at boot so a bench run records what it actually had.
static constexpr uint32_t kAudioQueueDepthMs = static_cast<uint32_t>(
    (static_cast<uint64_t>(kAudioQueueSlots) * kDerivFrameSamples * 1000ull) / kDerivSampleRateHz);

// Publish retry policy: after this many retries of the SAME batch fail, discard
// it so fresh audio flows (losing a stuck batch beats falling permanently behind).
static constexpr uint32_t kPublishBatchMaxRetries = 1;

// How old a batch may get while the link refuses work (Wi-Fi down, connection
// refused). It has to outlast one full timeout plus a full queue, or a batch
// that never got a chance would expire; beyond that it is stale.
static constexpr uint32_t kHeldBatchMaxAgeMs = kHttpTimeoutMs + kAudioQueueDepthMs;

// --- Network and backend ---
static constexpr const char* kServerBaseUrl = MMPR_NODECFG_SERVER_BASE_URL;
static constexpr bool kEnableBleScan = MMPR_ENABLE_BLE_SCAN == 1;
static constexpr uint16_t kBleScanIntervalUnits = MMPR_NODECFG_BLE_SCAN_INTERVAL_UNITS;
static constexpr uint16_t kBleScanWindowUnits = MMPR_NODECFG_BLE_SCAN_WINDOW_UNITS;
static constexpr uint32_t kBleReportIntervalMs = MMPR_NODECFG_BLE_REPORT_INTERVAL_MS;
static constexpr size_t kBleReportMaxObservations = MMPR_NODECFG_BLE_REPORT_MAX_OBSERVATIONS;
static constexpr uint32_t kBleAudioQueueHighWaterPackets = MMPR_NODECFG_BLE_AUDIO_QUEUE_HIGH_WATER_PACKETS;
static constexpr uint32_t kBleAudioQueueLowWaterPackets = MMPR_NODECFG_BLE_AUDIO_QUEUE_LOW_WATER_PACKETS;
static constexpr uint32_t kBleAudioPacketAgeLimitMs = MMPR_NODECFG_BLE_AUDIO_PACKET_AGE_LIMIT_MS;
static constexpr uint32_t kBleAudioRecoveryCooldownMs = MMPR_NODECFG_BLE_AUDIO_RECOVERY_COOLDOWN_MS;
static constexpr const char* kBleServerBaseUrl = MMPR_NODECFG_BLE_SERVER_BASE_URL;
static constexpr const char* kBleIngestPath = MMPR_NODECFG_BLE_INGEST_PATH;


static constexpr uint32_t kWiFiConnectTimeoutMs = 15000;
// kHttpTimeoutMs is derived above (see "Dynamic buffer sizing"). It bounds the
// async store-forward request; HttpFramePublisher::pollPublish is non-blocking
// and polled from the main loop, so a slow publish does not steal time from
// drainAvailableAudioFrames()/capture. Kept short so a stalled publish is
// abandoned quickly rather than backing up the capture queue.
// After a failed publish, skip network attempts briefly so capture and Wi-Fi polling recover.
static constexpr uint32_t kPublishFailureBackoffMs = 0;
// ingest control
static constexpr const char* kIngestPath = "/api/v1/ingest/binary";
// kAudioQueueSlots and kPublishBatchFrames are derived above.
static constexpr size_t kPublishBatchByteBudget = MMPR_NODECFG_PUBLISH_BATCH_BYTE_BUDGET;
static constexpr bool kUsePublishBatchByteBudget = MMPR_NODECFG_USE_PUBLISH_BATCH_BYTE_BUDGET == 1;

// Tiny debug/control listener for reading and chaning the current publish target
// Changes are RAM-only and reset on reboot.
static constexpr bool kEnablePublishTargetControlServer = true;
static constexpr bool kAllowRuntimePublishPortChange = true;
static constexpr uint16_t kPublishTargetControlPort = 8082;
static constexpr const char* kPublishTargetControlPath = "/api/v1/publish-target";

// Max samples per channel in a single published packet. Keep diagnostic HTTP POSTs near one TCP send window
static constexpr size_t kMaxPacketSamplesPerChannel = MMPR_NODECFG_AUDIO_FRAME_SAMPLES;

// --- Node identity ---
// Prefix only — the full node ID is built at runtime by appending the chip's
// unique board ID (last 4 hex digits) so each physical device is distinct.
// Synthetic builds get their own prefix so a bench stream pointed at a live
// server never overwrites the real node's record (geometry, history).
static constexpr const char* kNodeIdPrefix = kUseSyntheticAudio ? "bench-pico-" : "sirith-tetra-";
// Audio mode is expected to be chosen per board/configuration
// Synthetic mode advertises an N-sensor array so the real server accepts it
// (it requires frame.channels == len(sensor_offsets_m)): the tetra geometry at
// 4 channels, otherwise a planar ring (see sirith_tetrahedral.cpp).
static constexpr mmpr::NodeType kNodeType = kUseTdmAudio
    ? mmpr::NodeType::kSirithTetra
    : (kUseSyntheticAudio
           ? (MMPR_NODECFG_AUDIO_CHANNELS == 4 ? mmpr::NodeType::kSirithTetra : mmpr::NodeType::kSirithPlanar)
           : mmpr::NodeType::kPoint);
static constexpr bool kAdvertiseArrayGeometry = kUseTdmAudio || kUseSyntheticAudio;
static constexpr float kSyntheticRingRadiusM = 0.03f;
static constexpr size_t kMaxSyntheticChannels = 8;
static constexpr bool kNodeHasFallbackGeoPosition = true;
static constexpr float kNodeFallbackLatitudeDeg = 44.98698840878797f;
static constexpr float kNodeFallbackLongitudeDeg = -93.2579197515542f;
static constexpr float kNodeFallbackAltitudeM = 0.0f;

// Physical microphone geometry — centroid-centred, metres.
// Positions derived from the LIS2MDLTR / LSM6DSV16X sensor frame:
//   MK1 = (0, 50, 0) mm,  MK2 = (43.3, 25, 0) mm,
//   MK3 = (0, 0, 0) mm,   MK4 = (21.65, 25, 40.82) mm.
// Centroid = (16.2375, 25.0, 10.205) mm.
//
// Mic indices: 0 = MK1, 1 = MK2, 2 = MK3 (base), 3 = MK4 (top).
// Base-mic bearings from centroid in sensor frame:
//   MK2 ≈ 0°,  MK1 ≈ 120°,  MK3 ≈ 240°.
static constexpr mmpr::Vec3 kPhysicalSensorOffsetsM[4] = {
    {-0.016238f,  0.025000f, -0.010205f},  // MK1
    { 0.027063f,  0.000000f, -0.010205f},  // MK2
    {-0.016238f, -0.025000f, -0.010205f},  // MK3
    { 0.005413f,  0.000000f,  0.030615f},  // MK4 (top)
};

static constexpr mmpr::Vec3 kPointSensorOffsetsM[1] = {
    {0.0f, 0.0f, 0.0f},
};

// Coarse installation correction retained for existing 120-degree mounts.
// 0 = no correction, 1 = +120 degrees, 2 = +240 degrees.
static constexpr uint8_t kBasePlaneRotationSteps = 0;
// Clockwise installation heading from local-world +X, provisioned per node.
// This is the authoritative orientation when automatic compass orientation is not available
static constexpr float kProvisionedWorldHeadingDeg = 0.0f;

// TDM slot -> physical mic. Measured, not the schematic: swept-chirp impulse
// responses from three taped phone sources (2026-12-07, node 6b9b) fit only
// with slot s = mic s (7.9 us RMS over 9 TDOAs; the schematic order
// {1, 0, 3, 2} put every source at one wrong bearing). The schematic reads:
//   TDM1 = MK2, TDM2 = MK1, TDM3 = MK4, TDM4 = MK3,
// so the L/R pair inside each ADAU7112 is the other way round on the board.
static constexpr uint8_t kSlotToPhysicalMic[4] = {0, 1, 2, 3};

#if MMPR_ENABLE_BLE_SCAN
static constexpr const char* kTdmCapabilities[] = {
    "audio",
    "array_localization",
    "gps_optional",
    "temperature",
    "humidity",
    "ble_rssi",
};

static constexpr const char* kI2sMonoCapabilities[] = {
    "audio",
    "gps_optional",
    "temperature",
    "humidity",
    "ble_rssi",
};
#else
static constexpr const char* kTdmCapabilities[] = {
    "audio",
    "array_localization",
    "gps_optional",
    "temperature",
    "humidity",
};

static constexpr const char* kI2sMonoCapabilities[] = {
    "audio",
    "gps_optional",
    "temperature",
    "humidity",
};
#endif

static constexpr const char* const* kCapabilities =
    kAdvertiseArrayGeometry ? kTdmCapabilities : kI2sMonoCapabilities;
static constexpr size_t kCapabilityCount = kAdvertiseArrayGeometry
    ? (sizeof(kTdmCapabilities) / sizeof(kTdmCapabilities[0]))
    : (sizeof(kI2sMonoCapabilities) / sizeof(kI2sMonoCapabilities[0]));

static constexpr const char* kHardwareName = kUseTdmAudio
    ? "sirith_tetra_pico2w_tdm"
    : (kUseSyntheticAudio ? "sirith_tetra_pico2w_synthetic" : "sirith_tetra_pico2w_i2s_mono");
static constexpr const mmpr::Vec3* kSensorOffsetsM = kUseTdmAudio ? kPhysicalSensorOffsetsM : kPointSensorOffsetsM;
static constexpr size_t kSensorOffsetCount = kUseTdmAudio
    ? (sizeof(kPhysicalSensorOffsetsM) / sizeof(kPhysicalSensorOffsetsM[0]))
    : (sizeof(kPointSensorOffsetsM) / sizeof(kPointSensorOffsetsM[0]));

// --- Bring-up mode ---
// Bare-board validation avoids driving external buses
static constexpr bool kBareBoardValidationMode = false;
// GP26 controls a switched Vin rail through a FET and also drives an board LED.
// This rail does not power anything right now, and is optional
static constexpr bool kEnableExternalVFetRail = false;
static constexpr bool kEnableExternalAudioHardware = !kBareBoardValidationMode;
static constexpr bool kEnableExternalPeripheralBuses = !kBareBoardValidationMode;

// --- LED / status indicator ---
// P-channel FET on GP26 controls LED + switchable 3V3 power header.
// LOW = FET on (LED lit), HIGH = FET off (LED dark).
static constexpr uint8_t kLedPin = 26;
static constexpr uint32_t kLedBlinkFrames = 32;  // Toggle every N frames (~0.5s at 16kHz/1024)

// GP27 I2C activity LED.
// Hardware PWM dims average current (kActivityLedDimPercent% duty = ~2.6 mA at 33 mA full).
// Each I2C bus read triggers a brief full-brightness pulse; PWM resets to dim after
static constexpr uint8_t kActivityLedPin = 27;
static constexpr uint8_t kActivityLedDimPercent = 2;  // 2/100 duty => <1.0 mA
static constexpr uint32_t kActivityLedPulseMs = 40;   // visible flash duration

// --- Audio capture (TDM master) ---
static constexpr uint8_t kTdmDataPin = 7;  // SDATA input
static constexpr uint8_t kTdmBclkPin = 8;  // BCLK output
static constexpr uint8_t kTdmWsPin = 9;    // FSYNC/WS output (must be BCLK + 1)

static constexpr uint32_t kAudioSampleRateHz = MMPR_NODECFG_AUDIO_SAMPLE_RATE_HZ;
static constexpr uint32_t kAudioFrameSamples = MMPR_NODECFG_AUDIO_FRAME_SAMPLES;
// kAudioRingFrames is derived from the data rate (see "Dynamic buffer sizing").
static constexpr uint8_t kAudioValidBits = 24;  // ADAU7112 emits 24-bit PCM in 32-bit slots.
static constexpr uint8_t kAudioTdmSlots = 4;
static constexpr uint8_t kAudioSlotBits = 32;
// ADAU7112 TDM output typically has a 1-bit delay (I2S-style TDM). The first BCLK is High-Z,
// followed by 24 data bits (MSB first). To align the 24-bit payload's MSB to the sign bit (bit 31)
// of the 32-bit PIO word, a 1-bit left shift is required rather than a right shift.
static constexpr AudioSerialSampleEdge kAudioTdmSampleEdge = kTdmSampleEdge;
static constexpr int8_t kAudioTdmCaptureBitOffset = kTdmCaptureBitOffset;
static constexpr AudioDataPinBias kAudioTdmDataPinBias = kTdmDataPinBias;
static constexpr bool kAudioTdmEnableWordDiagnostics = kTdmEnableWordDiagnostics;
// Output channel order: MK1, MK2, MK3, MK4.
static constexpr uint8_t kOutputChannelToSlot[4] = {1, 0, 3, 2};
static constexpr bool kUseSafeDriveStrength = true;

// --- Audio capture (mono I2S master) ---
// Mono-I2S pin routing is board-specific. These defaults intentionally mirror
// the current audio bring-up wiring so the firmware compiles, but they do not
// guarantee a true separate I2S lane on this PCB. Update them per board when
// enabling kI2sMono so the selected lane matches the intended microphone path.
static constexpr uint8_t kI2sMonoDataPin = kTdmDataPin;
static constexpr uint8_t kI2sMonoBclkPin = kTdmBclkPin;
static constexpr uint8_t kI2sMonoWsPin = kTdmWsPin;
static constexpr uint32_t kI2sMonoSampleRateHz = MMPR_NODECFG_AUDIO_SAMPLE_RATE_HZ;
static constexpr uint32_t kI2sMonoFrameSamples = MMPR_NODECFG_AUDIO_FRAME_SAMPLES;
static constexpr uint8_t kI2sMonoSlotBits = 32;
static constexpr uint8_t kI2sMonoValidBits = 24;
// ICS-43434 uses standard I2S timing with the MSB delayed by one BCLK after
// LRCLK changes. It tri-states SD outside the active slot, so keep a weak
// pulldown available unless the board already provides one.
static constexpr AudioSerialSampleEdge kAudioI2sMonoSampleEdge = kI2sMonoSampleEdge;
static constexpr int8_t kAudioI2sMonoCaptureBitOffset = kI2sMonoCaptureBitOffset;
static constexpr AudioDataPinBias kAudioI2sMonoDataPinBias = kI2sMonoDataPinBias;
static constexpr bool kAudioI2sMonoEnableWordDiagnostics = kI2sMonoEnableWordDiagnostics;
static constexpr bool kI2sMonoPinsAliasTdmPins =
    (kI2sMonoDataPin == kTdmDataPin) &&
    (kI2sMonoBclkPin == kTdmBclkPin) &&
    (kI2sMonoWsPin == kTdmWsPin);

static constexpr uint32_t kActiveAudioSampleRateHz = kUseTdmAudio ? kAudioSampleRateHz : kI2sMonoSampleRateHz;
static constexpr uint32_t kActiveAudioFrameSamples = kUseTdmAudio ? kAudioFrameSamples : kI2sMonoFrameSamples;
static constexpr uint8_t kActiveAudioChannels = kUseTdmAudio
    ? 4u
    : (kUseSyntheticAudio ? static_cast<uint8_t>(MMPR_NODECFG_AUDIO_CHANNELS) : 1u);

// --- Optional GPS/PPS (M10Q style) ---
static constexpr bool kEnableGpsUart = true;
// we might want a "PSS active but NMEA failing" GPS status to help with this
static constexpr uint32_t kGpsBaudScanIntervalMs = 3000;
// Pin names are MCU-relative: module TX must connect to kGpsRxPin (GP13) for
// incoming NMEA; kGpsTxPin (GP12) is only MCU TX to the module RX.
static constexpr int kGpsTxPin = 12;
static constexpr int kGpsRxPin = 13;
// Configures the PPS-capable GPIO. Runtime clock discipline still tolerates no
// PPS at boot, stale PPS during a run, and later PPS recovery.
static constexpr int kGpsPpsPin = MMPR_NODECFG_GPS_PPS_PIN;
static constexpr uint32_t kGpsMissingSentenceTimeoutMs = 5000;
static constexpr uint32_t kGpsStaleFixTimeoutMs = 5000;
static constexpr const char* kGpsSignalStatus = "missing";
static constexpr const char* kGpsPositionSource = "fallback_static";

// --- Optional compass and IMU bus wiring ---
// GP18/GP19 map to I2C1 on RP2040/RP2350 pin mux.
static constexpr bool kEnableCompassAutoOrientation = false;
static constexpr bool kEnableImuTemperature = false;
static constexpr int kI2cSdaPin = 18;
static constexpr int kI2cSclPin = 19;
static constexpr uint32_t kI2cBaudHz = 400000;

// LIS2MDLTR magnetometer driver config.
static constexpr uint8_t kCompassI2cAddress7Bit = 0x1E;
static constexpr uint8_t kCompassOdrBits = 2;          // 0:10Hz, 1:20Hz, 2:50Hz, 3:100Hz(LP)
static constexpr bool kCompassEnableTempComp = true;
static constexpr bool kCompassEnableLpf = true;         // HW LPF: bandwidth = ODR/4
static constexpr bool kCompassEnableOffsetCancel = true; // SET/RESET offset cancellation
static constexpr float kCompassHardIronX = 0.0f;  // calibration offsets (LSB)
static constexpr float kCompassHardIronY = 0.0f;
static constexpr float kCompassHardIronZ = 0.0f;

// Auto-orientation estimator config (Kalman-filtered heading).
static constexpr uint32_t kCompassSampleIntervalMs = 200;
static constexpr float kCompassHeadingOffsetDeg = 0.0f;
static constexpr float kCompassMinFieldMagnitude = 50.0f;  // LSB, reject below this
static constexpr uint16_t kCompassStableSamplesRequired = 18;
static constexpr float kCompassKalmanQ = 0.001f;   // process noise  (deg²/step)
static constexpr float kCompassKalmanR = 4.0f;     // measurement noise (deg²)
static constexpr float kCompassKalmanInitP = 400.0f; // initial covariance (deg²)

// LSM6 family temperature
static constexpr uint8_t kImuI2cAddressPrimary7Bit = 0x6A;
static constexpr uint8_t kImuI2cAddressSecondary7Bit = 0x6B;
static constexpr uint32_t kImuTemperatureSampleIntervalMs = 2000;

// Sensirion SHT4x family environmental sensor (SHT45 on SparkFun SAM-M10Q carrier)
static constexpr bool kEnableSht45Environment = true;
static constexpr uint8_t kSht4xI2cAddress7Bit = 0x44;
static constexpr uint32_t kSht4xSampleIntervalMs = 2000;

// --- Time sync ---
// For standalone arrays, strict absolute UTC is optional; GPS/NTP can be enabled later.
static constexpr bool kEnableNtpSync = true;
static constexpr const char* kNtpServer = "pool.ntp.org";
static constexpr long kGmtOffsetSeconds = 0;
static constexpr int kDaylightOffsetSeconds = 0;

// --- GPS holdover / crystal frequency model ---
// Error-budget-based holdover window and temperature-compensation controls.
// Defaults reproduce the legacy fixed 60 s holdover on the cheap crystal
// (1 ppm x 60 s = 60000 ns). A TCXO hardware rev only lowers the drift
// uncertainty (e.g. 0.1 ppm -> 600 s at the same budget). Temperature
// compensation is shadow-mode only until the flag below is enabled.
static constexpr bool kEnableHoldoverTempComp = false;        // shadow mode
static constexpr double kHoldoverDriftUncertaintyPpm = 1.0;   // cheap XO; TCXO rev: 0.1
static constexpr uint64_t kHoldoverErrorBudgetNs = 60000ULL;  // = legacy 60 s @ 1 ppm
static constexpr uint64_t kHoldoverMaxAgeUs = 900000000ULL;   // 15 min hard cap

// Isolation switch for hardware regression testing. It disables only the
// optional holdover maintenance and MMB3 holdover telemetry; NTP/GPS time
// discipline remains active.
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
    MMPR_NODECFG_AUDIO_INPUT_MODE == 0 || MMPR_NODECFG_AUDIO_INPUT_MODE == 1 ||
        MMPR_NODECFG_AUDIO_INPUT_MODE == 2 || MMPR_NODECFG_AUDIO_INPUT_MODE == 3,
    "MMPR_NODECFG_AUDIO_INPUT_MODE must be 0 (TDM), 1 (I2S mono), 2 (reserved PDM), or 3 (synthetic)");
static_assert(
    MMPR_NODECFG_AUDIO_INPUT_MODE != 2,
    "MMPR_NODECFG_AUDIO_INPUT_MODE=2 reserves future PDM_DIRECT hardware and is not implemented yet");
// Gain shift + dither act on the 24-bit capture word; the pcm16-native synthetic
// and silence sources have nothing below the pcm16 LSB to recover.
static_assert(
    (kWireAudioSampleFormat.gainShiftBits == 0 && !kWireAudioSampleFormat.tpdfDither()) ||
        (!kUseSyntheticAudio && kEnableExternalAudioHardware),
    "wire gain shift / mode 1 needs the TDM or I2S capture source");
static_assert(
    MMPR_NODECFG_I2S_MONO_CHANNEL_SIDE == 0 || MMPR_NODECFG_I2S_MONO_CHANNEL_SIDE == 1,
    "MMPR_NODECFG_I2S_MONO_CHANNEL_SIDE must be 0 (left) or 1 (right)");
static_assert(
    MMPR_NODECFG_I2S_MONO_SAMPLE_EDGE == 0 || MMPR_NODECFG_I2S_MONO_SAMPLE_EDGE == 1,
    "MMPR_NODECFG_I2S_MONO_SAMPLE_EDGE must be 0 (rising) or 1 (falling)");
static_assert(
    MMPR_NODECFG_I2S_MONO_CAPTURE_BIT_OFFSET >= -8 && MMPR_NODECFG_I2S_MONO_CAPTURE_BIT_OFFSET <= 8,
    "MMPR_NODECFG_I2S_MONO_CAPTURE_BIT_OFFSET must be in [-8, 8]");
static_assert(
    MMPR_NODECFG_I2S_MONO_DATA_PIN_BIAS == 0 || MMPR_NODECFG_I2S_MONO_DATA_PIN_BIAS == 1,
    "MMPR_NODECFG_I2S_MONO_DATA_PIN_BIAS must be 0 (disabled) or 1 (pull-down)");
static_assert(
    MMPR_NODECFG_I2S_MONO_ENABLE_WORD_DIAGNOSTICS == 0 || MMPR_NODECFG_I2S_MONO_ENABLE_WORD_DIAGNOSTICS == 1,
    "MMPR_NODECFG_I2S_MONO_ENABLE_WORD_DIAGNOSTICS must be 0 or 1");
static_assert(
    MMPR_NODECFG_TDM_SAMPLE_EDGE == 0 || MMPR_NODECFG_TDM_SAMPLE_EDGE == 1,
    "MMPR_NODECFG_TDM_SAMPLE_EDGE must be 0 (rising) or 1 (falling)");
static_assert(
    MMPR_NODECFG_TDM_CAPTURE_BIT_OFFSET >= -8 && MMPR_NODECFG_TDM_CAPTURE_BIT_OFFSET <= 8,
    "MMPR_NODECFG_TDM_CAPTURE_BIT_OFFSET must be in [-8, 8]");
static_assert(
    MMPR_NODECFG_TDM_DATA_PIN_BIAS == 0 || MMPR_NODECFG_TDM_DATA_PIN_BIAS == 1,
    "MMPR_NODECFG_TDM_DATA_PIN_BIAS must be 0 (disabled) or 1 (pull-down)");
static_assert(
    MMPR_NODECFG_TDM_ENABLE_WORD_DIAGNOSTICS == 0 || MMPR_NODECFG_TDM_ENABLE_WORD_DIAGNOSTICS == 1,
    "MMPR_NODECFG_TDM_ENABLE_WORD_DIAGNOSTICS must be 0 or 1");
static_assert(
    !kUseSyntheticAudio || (MMPR_NODECFG_AUDIO_CHANNELS >= 1 && MMPR_NODECFG_AUDIO_CHANNELS <= kMaxSyntheticChannels),
    "synthetic audio supports 1-8 channels");
static_assert(kAudioSampleRateHz >= 12000 && kAudioSampleRateHz <= 96000, "audio sample rate must be 12-96 kHz");
static_assert(kAudioFrameSamples > 0 && kAudioFrameSamples <= 4096, "audio frame samples out of supported range");
static_assert(kAudioRingFrames > 0 && kAudioRingFrames <= 32, "audio ring frames must be 1-32");
static_assert(kAudioQueueSlots > 0 && kAudioQueueSlots <= 96, "audio queue slots must be 1-96");
static_assert(kPublishBatchFrames > 0 && kPublishBatchFrames <= 16, "publish batch frames must be 1-16");
static_assert(kPublishBatchByteBudget >= 4096 && kPublishBatchByteBudget <= 32768, "publish byte budget must be 4-32 KiB");
// Ring (32-bit DMA words) + publish queue (wire-encoded packets) + active publish batch
// must fit under the RAM ceiling. Derivation guarantees this; the assert also
// guards any manual -D override that would blow the budget.
static_assert(
    (kUseSyntheticAudio ? 0u
                        : static_cast<size_t>(kAudioFrameSamples) * static_cast<size_t>(kActiveAudioChannels) *
                              sizeof(uint32_t) * static_cast<size_t>(kAudioRingFrames)) +
        kDerivWideFrameBufferExtraBytes +
        (static_cast<size_t>(kMaxPacketSamplesPerChannel) * static_cast<size_t>(kActiveAudioChannels) *
         kWireBytesPerSample *
         (static_cast<size_t>(kAudioQueueSlots) +
          (kPublishBatchFrames < static_cast<size_t>(kAudioQueueSlots)
               ? kPublishBatchFrames
               : static_cast<size_t>(kAudioQueueSlots)))) <=
        kAudioBufferRamCeiling + (kAudioQueueSlotsAboveCeiling * kDerivPacketSlotBytes),
    "audio ring + queue + active batch budget exceeds kAudioBufferRamCeiling");

}  // namespace nodecfg
