#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "mmpr/IUplinkTransport.h"
#include "mmpr/IAudioSource.h"
#include "mmpr/IEnvironmentalSource.h"
#include "mmpr/NodeClock.h"
#include "mmpr/PcmSample.h"
#include "mmpr/Types.h"
#include "mmpr/WirePositionFix.h"

namespace mmpr {

// Fallback for callers that do not derive it from their timeout + queue depth.
inline constexpr uint32_t kDefaultHeldBatchMaxAgeMs = 3000;

struct RunnerStats {
  uint64_t framesCaptured = 0;
  uint64_t framesPublished = 0;
  uint64_t framesDropped = 0;
  uint64_t publishErrors = 0;
  uint64_t packetContinuityViolations = 0;
  uint64_t queueOverflows = 0;
  uint64_t discardedBatches = 0;
  // Publish attempts that failed before anything was sent and kept their batch.
  uint64_t heldPublishAttempts = 0;
  // Longest time between the starts of two loopOnce() calls since boot. Publish
  // timeouts are only checked from that loop, so a request that outlived its
  // timeout shows up here as a stalled main loop.
  uint32_t longestLoopGapUs = 0;
  uint32_t queuedPacketDepth = 0;
  uint32_t queuedPacketCapacity = 0;
  uint32_t activePublishPacketDepth = 0;
  uint32_t activePublishPacketCapacity = 0;
  uint32_t queueDepth = 0;
  uint64_t lastPacketAgeUs = 0;
  uint32_t lastAudioDrainDurationUs = 0;
  uint32_t lastPublisherPumpDurationUs = 0;
  uint32_t lastHoldoverMaintenanceDurationUs = 0;
  int lastPublishStatus = 0;
  PublishFailureStage lastPublishFailureStage = PublishFailureStage::kNone;
  int32_t lastPublishLwipError = 0;
  uint32_t consecutivePublishFailures = 0;
  uint64_t publishTimeoutFailures = 0;
  uint64_t publishConnectOrResetFailures = 0;
  uint64_t publishDnsFailures = 0;
  uint64_t publishWifiDownFailures = 0;
  uint32_t queueSlotsHighWater = 0;
  uint32_t queueSlotsCapacity = 0;
  uint32_t publishLatencyLastMs = 0;
  uint32_t publishLatencyEwmaMs = 0;
  uint32_t publishLatencyMaxMs = 0;
  uint32_t publishUploadLastMs = 0;
  uint32_t publishUploadEwmaMs = 0;
  uint32_t publishUploadMaxMs = 0;
  uint32_t publishServerWaitLastMs = 0;
  uint32_t publishServerWaitEwmaMs = 0;
  uint32_t publishServerWaitMaxMs = 0;
  uint64_t bytesSent = 0;  // request bytes ACKed by the receiver, all publishes
  uint32_t ringFramesHighWater = 0;
  uint32_t ringFramesCapacity = 0;
  int8_t wifiRssiDbm = 0;
  uint32_t heapFreeBytes = 0;
  uint32_t bootId = 0;
};

class NodeRunner {
 public:
  NodeRunner(
      const NodeDescriptor& descriptor,
      IAudioSource& audioSource,
      IUplinkTransport& publisher,
      NodeClock& clock,
      uint32_t logEveryFrames = 100,
      IEnvironmentalSource* environmentalSource = nullptr,
      size_t maxPacketSamplesPerChannel = 0,
      uint32_t publishFailureBackoffMs = 0,
      size_t publishBatchFrames = 4,
      size_t publishBatchByteBudget = 0,
      bool usePublishBatchByteBudget = false,
      size_t queueSlots = 0,
      uint32_t publishBatchMaxRetries = 1,
      bool enableClockHoldoverMaintenance = true,
      const WireAudioSampleFormat& wireSampleFormat = kLegacyWireAudioSampleFormat,
      uint32_t heldBatchMaxAgeMs = kDefaultHeldBatchMaxAgeMs);

  bool begin(
      bool syncNtp,
      const char* ntpServer = "pool.ntp.org",
      long gmtOffsetSeconds = 0,
      int daylightOffsetSeconds = 0);

  void loopOnce();

  const RunnerStats& stats() const { return stats_; }
  // The build's wire sample format (bits, gain shift, dither flag): what every
  // published frame's audio bytes are, and what section 0x0040 must declare.
  const WireAudioSampleFormat& wireSampleFormat() const { return wireSampleFormat_; }
  // Latest GPS fix / baked heading for MMB3 section 0x0080. The node main pushes
  // it after polling its GPS (the runner owns no GPS). Until the first call no
  // section is emitted, so nodes without a position source keep legacy bytes.
  void setReportedPositionFix(const WirePositionFix& fix) {
    reportedPositionFix_ = fix;
    hasReportedPositionFix_ = true;
  }
  bool shouldDeferAuxiliaryTransport(
      uint32_t nowMs,
      uint32_t queueHighWaterPackets,
      uint32_t queueLowWaterPackets,
      uint32_t packetAgeLimitMs,
      uint32_t recoveryCooldownMs) const;

 private:
  struct QueuedAudioPacket {
    // Interleaved samples already encoded for the wire (pcm16le or pcm24le).
    std::vector<uint8_t> wireSampleBytes;
    uint64_t startSampleIndex = 0;
    uint64_t endSampleIndex = 0;
    uint64_t startMonotonicUs = 0;
    uint64_t sequence = 0;
    bool hasEnvironmentalSample = false;
    EnvironmentalSample environmentalSample = {};
  };

  bool enqueueCurrentPacket(
      uint64_t packetEndSampleIndex,
      const EnvironmentalSample* environmentalSample);
  void dropOldestQueuedPacket();
  bool popQueuedPacket(QueuedAudioPacket& packet);
  AudioFrame buildFrameForPacket(const QueuedAudioPacket& packet, uint64_t publishMonotonicUs);
  bool fillActivePublishBatch();
  void clearActivePublishBatch();
  void discardExpiredHeldBatch(uint64_t nowUs);
  void recordLoopGap(uint64_t loopStartedUs);
  void drainAvailableAudioFrames();
  void processCapturedFrame(
      const AudioCaptureTimestamp& captureTimestamp,
      const EnvironmentalSample* environmentalSample);
  void pumpPublisher();
  void startNextPublishIfPossible();
  void onPublishSuccess();
  void onPublishFailure(const PublishResult& result, uint32_t nowMs);
  uint32_t adaptivePublishBackoffMs() const;
  bool shouldBypassAdaptiveBackoff() const;
  uint32_t effectiveQueueDepth() const;
  uint32_t effectiveQueueCapacity() const;
  void refreshSlowTelemetry(uint32_t nowMs);
  bool frameBufferReady() const { return frameBuffer_ != nullptr || frameBuffer24_ != nullptr; }
  size_t wireSamplesPerChannel(const std::vector<uint8_t>& wireBytes) const;
  void appendFrameChunkAsWireBytes(size_t firstInterleavedSample, size_t interleavedSampleCount);

  const NodeDescriptor& descriptor_;
  IAudioSource& audioSource_;
  IUplinkTransport& publisher_;
  IEnvironmentalSource* environmentalSource_ = nullptr;
  bool environmentalSourceReady_ = false;
  NodeClock& clock_;

  // Exactly one frame buffer is allocated: pcm16 for 16-bit wire formats,
  // signed 24 in int32 for pcm24.
  int16_t* frameBuffer_ = nullptr;
  int32_t* frameBuffer24_ = nullptr;
  size_t frameBufferSamples_ = 0;
  WireAudioSampleFormat wireSampleFormat_ = kLegacyWireAudioSampleFormat;
  bool hasReportedPositionFix_ = false;
  WirePositionFix reportedPositionFix_ = {};
  size_t wireBytesPerSampleFrame_ = 0;  // bytes per sample x channels
  std::vector<uint8_t> packetWireBytes_;
  bool packetOpen_ = false;
  uint64_t packetStartSampleIndex_ = 0;
  uint64_t packetStartMonotonicUs_ = 0;
  uint64_t packetTargetEndSampleIndex_ = 0;
  bool haveExpectedNextSampleIndex_ = false;
  uint64_t expectedNextSampleIndex_ = 0;
  uint64_t sequence_ = 0;
  uint32_t logEveryFrames_ = 100;
  uint64_t lastLoggedFrameCount_ = 0;
  size_t maxPacketSamplesPerChannel_ = 0;
  uint32_t publishFailureBackoffMs_ = 0;
  size_t publishBatchFrames_ = 4;
  size_t publishBatchByteBudget_ = 0;
  bool usePublishBatchByteBudget_ = false;
  uint32_t nextPublishAttemptMs_ = 0;
  std::vector<QueuedAudioPacket> queuedPackets_;
  size_t queueHead_ = 0;
  size_t queueDepth_ = 0;
  std::vector<QueuedAudioPacket> activePublishPackets_;
  std::vector<AudioFrame> publishFrameScratch_;
  std::vector<const EnvironmentalSample*> publishEnvironmentScratch_;
  size_t activePublishBatchSize_ = 0;
  bool activePublishBatchValid_ = false;
  uint32_t activeBatchAttempts_ = 0;
  uint32_t publishBatchMaxRetries_ = 1;
  bool activeBatchHeld_ = false;  // last attempt failed before sending anything
  uint32_t heldBatchMaxAgeMs_ = kDefaultHeldBatchMaxAgeMs;
  uint64_t lastLoopStartedUs_ = 0;
  uint32_t lastTelemetryRefreshMs_ = 0;
  uint32_t lastAudioTransportFailureMs_ = 0;
  bool enableClockHoldoverMaintenance_ = true;

  RunnerStats stats_ = {};
};

}  // namespace mmpr
