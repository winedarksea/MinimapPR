#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "mmpr/IAudioSource.h"
#include "mmpr/PcmSample.h"
#include "mmpr/WirePositionFix.h"

namespace mmpr {

enum class PublishFailureStage : uint8_t {
  kNone = 0,
  kDns = 1,
  kConnect = 2,
  kSend = 3,
  kRecv = 4,
  kResponseParse = 5,
  kTimeout = 6,
  kWiFiDisconnected = 7,
};

enum class NodeType {
  kPoint,
  kSirithTetra,
  kSirithPlanar,
  kUnknown,
};

enum class TimeQuality {
  kGpsLocked,
  kGpsHoldover,
  kNtpDisciplined,
  kFreeRunning,
};

struct GeoPoint {
  float lat;
  float lon;
  float altM;
};

struct Vec3 {
  float x;
  float y;
  float z;
};

struct NodeDescriptor {
  const char* id;
  NodeType type;
  bool hasGeoPosition;
  GeoPoint geoPosition;

  const Vec3* sensorOffsetsM;
  size_t sensorCount;

  const char* const* capabilities;
  size_t capabilityCount;

  const char* hardwareName;
  const char* firmwareVersion;
  const char* gpsSignalStatus;
  const char* positionSource;
  uint32_t bootCount;
};

inline constexpr GeoPoint makeGeoPoint(float lat, float lon, float altM) {
  return GeoPoint{lat, lon, altM};
}

struct AudioFrame {
  uint64_t startTimeNs;
  uint64_t endTimeNs;
  uint64_t startSampleIndex;
  uint64_t endSampleIndex;
  uint32_t sampleRateHz;
  uint8_t channels;
  AudioSourceType audioSourceType = AudioSourceType::kSynthetic;
  uint64_t sequence;
  uint64_t toaNs;
  uint64_t torNs;
  TimeQuality timeQuality;
  bool hasTimingDiagnostics;
  bool timingHasGpsAnchor;
  uint32_t ppsEdgeCount;
  uint32_t dmaRingSlotIndex;
  int64_t ppsPhaseErrorNs;
  double estimatedPpm;
  const int16_t* interleavedSamples;
  size_t samplesPerChannel;
  uint64_t runnerFramesCaptured = 0;
  uint64_t runnerFramesDropped = 0;
  uint64_t runnerContinuityViolations = 0;
  uint64_t runnerPublishErrors = 0;
  uint32_t runnerQueueDepth = 0;
  uint64_t runnerQueueOverflows = 0;
  int runnerLastPublishStatus = 0;
  uint64_t packetAgeUs = 0;
  PublishFailureStage runnerLastPublishFailureStage = PublishFailureStage::kNone;
  int32_t runnerLastPublishLwipError = 0;
  uint32_t runnerConsecutivePublishFailures = 0;
  uint64_t runnerPublishTimeoutFailures = 0;
  uint64_t runnerPublishConnectOrResetFailures = 0;
  uint64_t runnerPublishDnsFailures = 0;
  uint64_t runnerPublishWifiDownFailures = 0;
  uint32_t ringFramesHighWater = 0;
  uint32_t ringFramesCapacity = 0;
  uint32_t queueSlotsHighWater = 0;
  uint32_t queueSlotsCapacity = 0;
  uint32_t publishLatencyLastMs = 0;
  uint32_t publishLatencyEwmaMs = 0;
  uint32_t publishLatencyMaxMs = 0;
  int8_t wifiRssiDbm = 0;
  uint32_t heapFreeBytes = 0;
  uint32_t bootId = 0;
  bool hasClockHoldoverDiagnostics = false;
  // Clock holdover diagnostics (telemetry only). Appended at the struct tail so
  // the positional aggregate init in NodeRunner stays valid; these are assigned
  // by name after that init.
  bool holdoverActive = false;
  uint32_t holdoverAgeMs = 0;
  uint32_t predictedErrorNs = 0;
  bool ltValid = false;
  float ltPpm = 0.0f;
  float ltSigmaPpm = 0.0f;
  bool tempModelValid = false;
  bool tempCompApplied = false;
  float tempSlopePpmPerC = 0.0f;
  float tempResidRmsPpm = 0.0f;
  // What the audio bytes behind interleavedSamples are (pcm16le/pcm24le, gain
  // shift, dither). Non-legacy formats emit MMB3 section 0x0040.
  WireAudioSampleFormat audioSampleFormat = kLegacyWireAudioSampleFormat;
  // MMB3 section 0x0080; serialized only on the first frame of a binary batch.
  bool hasPositionFixSection = false;
  WirePositionFix positionFix = {};
};

struct EnvironmentalSample {
  bool hasTemperatureC = false;
  float temperatureC = 0.0f;
  bool hasHumidityFraction = false;
  float humidityFraction = 0.0f;
  const char* temperatureSource = nullptr;
};

struct PublishResult {
  bool ok = false;
  int statusCode = -1;
  PublishFailureStage failureStage = PublishFailureStage::kNone;
  int32_t lwipError = 0;
  // True only when the link failed before any byte of this request was handed to
  // it (Wi-Fi down, connection refused), so the server cannot hold any of the
  // batch and the same batch may succeed later. Encoding and memory errors send
  // nothing either but leave this false: repeating them would not help.
  bool linkFailedBeforeSending = false;
  uint32_t latencyMs = 0;
  // latencyMs split: request start -> last request byte ACKed (includes any
  // connect), then last ACK -> response complete. Separates a link limit
  // (upload) from a protocol/server limit (serverWait). uploadComplete is
  // false when the request never got all bytes ACKed (e.g. timed out mid-send).
  bool uploadComplete = false;
  uint32_t uploadMs = 0;
  uint32_t serverWaitMs = 0;
  uint32_t bytesAcked = 0;
  std::string responseBody;
};

}  // namespace mmpr
