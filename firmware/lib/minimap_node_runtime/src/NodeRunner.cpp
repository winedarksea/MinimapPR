#include "mmpr/NodeRunner.h"

#include <cstdio>
#include <inttypes.h>
#include <new>
#include <algorithm>
#include <utility>
#include <vector>

#include "mmpr/AudioTransportQos.h"
#include "mmpr/PlatformTime.h"
#include "mmpr/UplinkFailure.h"

namespace mmpr {
namespace {

constexpr uint64_t kNsPerSecond = 1000000000ULL;
constexpr size_t kDefaultQueuedPacketSlots = 40;
constexpr size_t kDefaultPublishBatchFrames = 4;
constexpr size_t kDefaultPublishBatchByteBudget = 20480;
constexpr uint32_t kQueueDepthBypassThreshold = 32;
constexpr uint32_t kSlowTelemetryRefreshMs = 15000;

uint64_t nextUtcSecondBoundary(uint64_t utcNs) {
  return ((utcNs / kNsPerSecond) + 1ULL) * kNsPerSecond;
}

bool deadlineReached(uint32_t nowMs, uint32_t deadlineMs) {
  return static_cast<int32_t>(nowMs - deadlineMs) >= 0;
}

// last / EWMA (alpha 1/8, seeded by the first sample) / max for a latency metric.
void recordLatencySample(uint32_t sampleMs, uint32_t& lastMs, uint32_t& ewmaMs, uint32_t& maxMs) {
  lastMs = sampleMs;
  if (sampleMs > maxMs) {
    maxMs = sampleMs;
  }
  ewmaMs = ewmaMs == 0 ? sampleMs : ((ewmaMs * 7u) + sampleMs + 4u) / 8u;
}

}  // namespace

NodeRunner::NodeRunner(
    const NodeDescriptor& descriptor,
    IAudioSource& audioSource,
    IUplinkTransport& publisher,
    NodeClock& clock,
    uint32_t logEveryFrames,
    IEnvironmentalSource* environmentalSource,
    size_t maxPacketSamplesPerChannel,
    uint32_t publishFailureBackoffMs,
    size_t publishBatchFrames,
    size_t publishBatchByteBudget,
    bool usePublishBatchByteBudget,
    size_t queueSlots,
    uint32_t publishBatchMaxRetries,
    bool enableClockHoldoverMaintenance,
    const WireAudioSampleFormat& wireSampleFormat,
    uint32_t heldBatchMaxAgeMs)
    : descriptor_(descriptor),
      audioSource_(audioSource),
      publisher_(publisher),
      environmentalSource_(environmentalSource),
      clock_(clock),
      logEveryFrames_(logEveryFrames),
      maxPacketSamplesPerChannel_(maxPacketSamplesPerChannel),
      publishFailureBackoffMs_(publishFailureBackoffMs),
      publishBatchFrames_(publishBatchFrames > 0 ? publishBatchFrames : kDefaultPublishBatchFrames),
      publishBatchByteBudget_(publishBatchByteBudget > 0 ? publishBatchByteBudget : kDefaultPublishBatchByteBudget) {
  usePublishBatchByteBudget_ = usePublishBatchByteBudget;
  publishBatchMaxRetries_ = publishBatchMaxRetries;
  enableClockHoldoverMaintenance_ = enableClockHoldoverMaintenance;
  wireSampleFormat_ = wireSampleFormat;
  heldBatchMaxAgeMs_ = heldBatchMaxAgeMs;
  stats_.queueSlotsCapacity = static_cast<uint32_t>(queueSlots > 0 ? queueSlots : kDefaultQueuedPacketSlots);
}

bool NodeRunner::begin(bool syncNtp, const char* ntpServer, long gmtOffsetSeconds, int daylightOffsetSeconds) {
  if (!isValidWireAudioSampleFormat(wireSampleFormat_) ||
      !audioSource_.supportsWireSampleFormat(wireSampleFormat_)) {
    std::printf(
        "[node] audio source cannot deliver wire format bits=%u shift=%u flags=0x%02x\n",
        static_cast<unsigned>(wireSampleFormat_.bitsPerSample),
        static_cast<unsigned>(wireSampleFormat_.gainShiftBits),
        static_cast<unsigned>(wireSampleFormat_.flags));
    return false;
  }
  if (!audioSource_.begin()) {
    std::printf("[node] audio source init failed\n");
    return false;
  }

  wireBytesPerSampleFrame_ = wireSampleFormat_.bytesPerSample() * static_cast<size_t>(audioSource_.channels());

  frameBufferSamples_ = audioSource_.frameSamples() * static_cast<size_t>(audioSource_.channels());
  if (wireSampleFormat_.bitsPerSample == 24) {
    frameBuffer24_ = new (std::nothrow) int32_t[frameBufferSamples_];
  } else {
    frameBuffer_ = new (std::nothrow) int16_t[frameBufferSamples_];
  }
  if (!frameBufferReady()) {
    std::printf("[node] unable to allocate frame buffer\n");
    return false;
  }

  clock_.begin(
      audioSource_.sampleRateHz(),
      audioSource_.frameSamples(),
      syncNtp,
      ntpServer,
      gmtOffsetSeconds,
      daylightOffsetSeconds);
  stats_.bootId = static_cast<uint32_t>(nowMonotonicUs() ^ (reinterpret_cast<uintptr_t>(this) >> 2));

  if (environmentalSource_ != nullptr) {
    environmentalSourceReady_ = environmentalSource_->begin();
    if (!environmentalSourceReady_) {
      std::printf("[node] environmental source unavailable; continuing without telemetry\n");
    } else {
      std::printf("[node] environmental source enabled\n");
    }
  }

  // Bound the packet vector reservation. The previous version reserved a full
  // second of interleaved audio (sampleRate * channels * 2 bytes), which on a
  // 4-channel 16 kHz config is 128 KB. On the RP2350 (520 KB SRAM) that
  // competes with the 256 KB DMA ring + CYW43/lwIP heap and either throws
  // bad_alloc (terminate, then watchdog reset) or fragments the heap so the
  // first publish allocation fails. Cap at maxPacketSamplesPerChannel_ when
  // configured; fall back to a 1-second reserve only if no cap was provided.
  packetWireBytes_.clear();
  {
    const size_t maxSamplesPerChannel =
        (maxPacketSamplesPerChannel_ > 0) ? maxPacketSamplesPerChannel_
                                          : audioSource_.sampleRateHz();
    // Packets hold wire bytes, so a pcm24 build spends 1.5x the RAM per slot;
    // node_config.h derives fewer queue slots (shorter queue in ms) to match.
    const size_t packetBytes = maxSamplesPerChannel * wireBytesPerSampleFrame_;
    packetWireBytes_.reserve(packetBytes);
    const size_t queueSlots = std::max<size_t>(1, stats_.queueSlotsCapacity);
    queuedPackets_.resize(queueSlots);
    for (QueuedAudioPacket& packet : queuedPackets_) {
      packet.wireSampleBytes.reserve(packetBytes);
    }
    const size_t maxActivePacketsByBudget = packetBytes > 0
        ? std::max<size_t>(1, publishBatchByteBudget_ / packetBytes)
        : publishBatchFrames_;
    const size_t activePacketSlots = usePublishBatchByteBudget_
        ? maxActivePacketsByBudget
        : publishBatchFrames_;
    activePublishPackets_.resize(std::min(queueSlots, std::max<size_t>(1, activePacketSlots)));
    for (QueuedAudioPacket& packet : activePublishPackets_) {
      packet.wireSampleBytes.reserve(packetBytes);
    }
    publishFrameScratch_.reserve(activePublishPackets_.size());
    publishEnvironmentScratch_.reserve(activePublishPackets_.size());
  }
  stats_.queueSlotsCapacity = static_cast<uint32_t>(queuedPackets_.size());
  stats_.queuedPacketCapacity = stats_.queueSlotsCapacity;
  stats_.activePublishPacketCapacity = static_cast<uint32_t>(activePublishPackets_.size());
  stats_.ringFramesCapacity = audioSource_.ringFramesCapacity();
  stats_.ringFramesHighWater = audioSource_.ringFramesHighWater();

  std::printf(
      "[node] started id=%s channels=%u sample_rate=%lu frame_samples=%u wire_bits=%u gain_shift=%u "
      "dither=%u endpoint=%s\n",
      descriptor_.id,
      static_cast<unsigned>(audioSource_.channels()),
      static_cast<unsigned long>(audioSource_.sampleRateHz()),
      static_cast<unsigned>(audioSource_.frameSamples()),
      static_cast<unsigned>(wireSampleFormat_.bitsPerSample),
      static_cast<unsigned>(wireSampleFormat_.gainShiftBits),
      wireSampleFormat_.tpdfDither() ? 1u : 0u,
      publisher_.endpointUrl().c_str());

  return true;
}

bool NodeRunner::enqueueCurrentPacket(
    uint64_t packetEndSampleIndex,
    const EnvironmentalSample* environmentalSample) {
  if (!packetOpen_ || packetWireBytes_.empty() || packetEndSampleIndex <= packetStartSampleIndex_) {
    packetOpen_ = false;
    packetWireBytes_.clear();
    packetTargetEndSampleIndex_ = 0;
    packetStartMonotonicUs_ = 0;
    return false;
  }

  if (queuedPackets_.empty()) {
    packetOpen_ = false;
    packetWireBytes_.clear();
    packetTargetEndSampleIndex_ = 0;
    packetStartMonotonicUs_ = 0;
    return false;
  }
  if (queueDepth_ >= queuedPackets_.size()) {
    dropOldestQueuedPacket();
  }
  const size_t writeIndex = (queueHead_ + queueDepth_) % queuedPackets_.size();
  QueuedAudioPacket& packet = queuedPackets_[writeIndex];
  packet.wireSampleBytes.assign(packetWireBytes_.begin(), packetWireBytes_.end());
  packet.startSampleIndex = packetStartSampleIndex_;
  packet.endSampleIndex = packetEndSampleIndex;
  packet.startMonotonicUs = packetStartMonotonicUs_;
  packet.sequence = sequence_++;
  packet.hasEnvironmentalSample = false;
  if (environmentalSample != nullptr) {
    packet.hasEnvironmentalSample = true;
    packet.environmentalSample = *environmentalSample;
  }
  ++queueDepth_;
  stats_.queuedPacketDepth = static_cast<uint32_t>(queueDepth_);
  stats_.queueDepth = effectiveQueueDepth();
  if (stats_.queuedPacketDepth > stats_.queueSlotsHighWater) {
    stats_.queueSlotsHighWater = stats_.queuedPacketDepth;
  }

  packetOpen_ = false;
  packetWireBytes_.clear();
  packetTargetEndSampleIndex_ = 0;
  packetStartMonotonicUs_ = 0;
  return true;
}

void NodeRunner::dropOldestQueuedPacket() {
  if (queueDepth_ == 0 || queuedPackets_.empty()) {
    return;
  }
  queueHead_ = (queueHead_ + 1u) % queuedPackets_.size();
  --queueDepth_;
  stats_.queuedPacketDepth = static_cast<uint32_t>(queueDepth_);
  ++stats_.queueOverflows;
}

bool NodeRunner::popQueuedPacket(QueuedAudioPacket& packet) {
  if (queueDepth_ == 0 || queuedPackets_.empty()) {
    return false;
  }
  packet = queuedPackets_[queueHead_];
  queuedPackets_[queueHead_].wireSampleBytes.clear();
  queuedPackets_[queueHead_].hasEnvironmentalSample = false;
  queueHead_ = (queueHead_ + 1u) % queuedPackets_.size();
  --queueDepth_;
  stats_.queuedPacketDepth = static_cast<uint32_t>(queueDepth_);
  stats_.queueDepth = effectiveQueueDepth();
  return true;
}

uint32_t NodeRunner::effectiveQueueDepth() const {
  return static_cast<uint32_t>(queueDepth_ + (activePublishBatchValid_ ? activePublishBatchSize_ : 0u));
}

uint32_t NodeRunner::effectiveQueueCapacity() const {
  return static_cast<uint32_t>(queuedPackets_.size() + activePublishPackets_.size());
}

bool NodeRunner::shouldDeferAuxiliaryTransport(
    uint32_t nowMs,
    uint32_t queueHighWaterPackets,
    uint32_t queueLowWaterPackets,
    uint32_t packetAgeLimitMs,
    uint32_t recoveryCooldownMs) const {
  return mmpr::shouldDeferAuxiliaryTransport({
      publisher_.publishInProgress(),
      static_cast<uint32_t>(queueDepth_),
      stats_.lastPacketAgeUs,
      lastAudioTransportFailureMs_ != 0,
      lastAudioTransportFailureMs_,
      nowMs,
      queueHighWaterPackets,
      queueLowWaterPackets,
      packetAgeLimitMs,
      recoveryCooldownMs,
  });
}

AudioFrame NodeRunner::buildFrameForPacket(const QueuedAudioPacket& packet, uint64_t publishMonotonicUs) {
  // Stamp TOA from the current UTC epoch plus the DMA-captured monotonic age of
  // the packet. This keeps recent audio tied to the clock correction that is
  // valid at publish time while preserving the precise capture offset.
  const uint64_t elapsedSamples = packet.endSampleIndex - packet.startSampleIndex;
  const uint64_t durationNs =
      (elapsedSamples * kNsPerSecond) / static_cast<uint64_t>(audioSource_.sampleRateHz());
  const uint64_t receiptNs = clock_.utcAtMonotonicUs(publishMonotonicUs);
  uint64_t packetAgeNs = 0;
  uint64_t utcStartNs = 0;
  uint64_t utcEndNs = 0;
  if (packet.startMonotonicUs > 0 && publishMonotonicUs >= packet.startMonotonicUs) {
    packetAgeNs = (publishMonotonicUs - packet.startMonotonicUs) * 1000ULL;
    utcStartNs = receiptNs > packetAgeNs ? receiptNs - packetAgeNs : 0;
    utcEndNs = utcStartNs + durationNs;
  } else {
    utcStartNs = clock_.utcAtSampleIndex(packet.startSampleIndex);
    utcEndNs = clock_.utcAtSampleIndex(packet.endSampleIndex);
    if (utcEndNs < utcStartNs) {
      utcEndNs = utcStartNs + durationNs;
    }
  }
  PacketTimingDiagnostics timingDiagnostics = {};
  const bool haveTimingDiagnostics = clock_.currentPacketTimingDiagnostics(timingDiagnostics);
  AudioFrame frame = {
      utcStartNs,
      utcEndNs,
      packet.startSampleIndex,
      packet.endSampleIndex,
      audioSource_.sampleRateHz(),
      audioSource_.channels(),
      audioSource_.sourceType(),
      packet.sequence,
      utcStartNs,
      receiptNs,
      clock_.timeQuality(),
      haveTimingDiagnostics,
      timingDiagnostics.hasGpsAnchor,
      timingDiagnostics.ppsEdgeCount,
      timingDiagnostics.dmaRingSlotIndex,
      timingDiagnostics.ppsPhaseErrorNs,
      timingDiagnostics.estimatedPpm,
      // Wire-encoded bytes (pcm16le or pcm24le); the serializer only ever reads
      // this as raw bytes, never as int16 values.
      reinterpret_cast<const int16_t*>(packet.wireSampleBytes.data()),
      wireSamplesPerChannel(packet.wireSampleBytes),
      stats_.framesCaptured,
      stats_.framesDropped,
      stats_.packetContinuityViolations,
      stats_.publishErrors,
      effectiveQueueDepth(),
      stats_.queueOverflows,
      stats_.lastPublishStatus,
      packetAgeNs / 1000ULL,
      stats_.lastPublishFailureStage,
      stats_.lastPublishLwipError,
      stats_.consecutivePublishFailures,
      stats_.publishTimeoutFailures,
      stats_.publishConnectOrResetFailures,
      stats_.publishDnsFailures,
      stats_.publishWifiDownFailures,
      audioSource_.ringFramesHighWater(),
      audioSource_.ringFramesCapacity(),
      stats_.queueSlotsHighWater,
      effectiveQueueCapacity(),
      stats_.publishLatencyLastMs,
      stats_.publishLatencyEwmaMs,
      stats_.publishLatencyMaxMs,
      stats_.wifiRssiDbm,
      stats_.heapFreeBytes,
      stats_.bootId,
  };
  // Holdover diagnostics are tail-appended fields; assign by name after the
  // positional aggregate init above.
  frame.holdoverActive = timingDiagnostics.holdoverActive;
  frame.hasClockHoldoverDiagnostics = enableClockHoldoverMaintenance_;
  frame.holdoverAgeMs = timingDiagnostics.holdoverAgeMs;
  frame.predictedErrorNs = timingDiagnostics.predictedErrorNs;
  frame.ltValid = timingDiagnostics.ltValid;
  frame.ltPpm = static_cast<float>(timingDiagnostics.ltPpm);
  frame.ltSigmaPpm = static_cast<float>(timingDiagnostics.ltSigmaPpm);
  frame.tempModelValid = timingDiagnostics.tempModelValid;
  frame.tempCompApplied = timingDiagnostics.tempCompApplied;
  frame.tempSlopePpmPerC = static_cast<float>(timingDiagnostics.tempSlopePpmPerC);
  frame.tempResidRmsPpm = static_cast<float>(timingDiagnostics.tempResidRmsPpm);
  // The serializer sizes the audio payload and emits section 0x0040 from this.
  frame.audioSampleFormat = wireSampleFormat_;
  frame.hasPositionFixSection = hasReportedPositionFix_;
  frame.positionFix = reportedPositionFix_;
  stats_.lastPacketAgeUs = packetAgeNs / 1000ULL;
  return frame;
}

bool NodeRunner::fillActivePublishBatch() {
  if (activePublishBatchValid_) {
    return true;
  }
  if (queueDepth_ == 0) {
    activePublishBatchSize_ = 0;
    return false;
  }

  activePublishBatchSize_ = 0;
  size_t accumulatedAudioBytes = 0;
  while (queueDepth_ > 0 && activePublishBatchSize_ < activePublishPackets_.size()) {
    QueuedAudioPacket& packet = activePublishPackets_[activePublishBatchSize_];
    if (!popQueuedPacket(packet)) {
      break;
    }
    const size_t packetBytes = packet.wireSampleBytes.size();
    if (usePublishBatchByteBudget_ && activePublishBatchSize_ > 0 &&
        accumulatedAudioBytes + packetBytes > publishBatchByteBudget_) {
      const size_t writeIndex = (queueHead_ + queuedPackets_.size() - 1u) % queuedPackets_.size();
      queuedPackets_[writeIndex] = packet;
      queueHead_ = writeIndex;
      ++queueDepth_;
      break;
    }
    accumulatedAudioBytes += packetBytes;
    ++activePublishBatchSize_;
  }
  activePublishBatchValid_ = activePublishBatchSize_ > 0;
  stats_.activePublishPacketDepth = static_cast<uint32_t>(activePublishBatchSize_);
  stats_.queuedPacketDepth = static_cast<uint32_t>(queueDepth_);
  stats_.queueDepth = effectiveQueueDepth();
  return activePublishBatchValid_;
}

void NodeRunner::clearActivePublishBatch() {
  for (size_t i = 0; i < activePublishBatchSize_ && i < activePublishPackets_.size(); ++i) {
    activePublishPackets_[i].wireSampleBytes.clear();
    activePublishPackets_[i].hasEnvironmentalSample = false;
  }
  activePublishBatchSize_ = 0;
  activePublishBatchValid_ = false;
  stats_.activePublishPacketDepth = 0;
  activeBatchAttempts_ = 0;
  activeBatchHeld_ = false;
  stats_.queueDepth = effectiveQueueDepth();
}

// A held batch is older than everything in the queue. Without a limit the first
// batch of a long outage would be sent when it ends, long out of date.
void NodeRunner::discardExpiredHeldBatch(uint64_t nowUs) {
  if (!activePublishBatchValid_ || !activeBatchHeld_) {
    return;
  }
  const uint64_t capturedUs = activePublishPackets_[0].startMonotonicUs;
  if (nowUs < capturedUs + (static_cast<uint64_t>(heldBatchMaxAgeMs_) * 1000ULL)) {
    return;
  }
  ++stats_.discardedBatches;
  clearActivePublishBatch();
}

void NodeRunner::recordLoopGap(uint64_t loopStartedUs) {
  if (lastLoopStartedUs_ != 0) {
    const uint32_t gapUs = static_cast<uint32_t>(
        std::min<uint64_t>(loopStartedUs - lastLoopStartedUs_, UINT32_MAX));
    stats_.longestLoopGapUs = std::max(stats_.longestLoopGapUs, gapUs);
  }
  lastLoopStartedUs_ = loopStartedUs;
}

uint32_t NodeRunner::adaptivePublishBackoffMs() const {
  const uint32_t failures = stats_.consecutivePublishFailures;
  if (failures <= 1) {
    return 0;
  }
  if (failures == 2) {
    return 25;
  }
  if (failures == 3) {
    return 50;
  }
  if (failures == 4) {
    return 100;
  }
  return 200;
}

bool NodeRunner::shouldBypassAdaptiveBackoff() const {
  // Never bypass backoff for HTTP 4xx responses. The server is explicitly
  // rejecting the request (e.g., 410 Gone when direct ingest is disabled),
  // so retrying immediately just saturates CPU and Wi-Fi without making
  // forward progress. Transient transport failures still bypass when the
  // queue is deep so we can drain before audio is dropped.
  if (stats_.lastPublishStatus >= 400 && stats_.lastPublishStatus < 500) {
    return false;
  }
  return effectiveQueueDepth() >= kQueueDepthBypassThreshold;
}

void NodeRunner::refreshSlowTelemetry(uint32_t nowMs) {
  stats_.ringFramesCapacity = audioSource_.ringFramesCapacity();
  stats_.ringFramesHighWater = audioSource_.ringFramesHighWater();

  if (lastTelemetryRefreshMs_ != 0 &&
      !deadlineReached(nowMs, lastTelemetryRefreshMs_ + kSlowTelemetryRefreshMs)) {
    return;
  }
  if (publisher_.publishInProgress()) {
    // Defer to the next call rather than resetting lastTelemetryRefreshMs_,
    // so we retry as soon as the in-flight publish clears instead of waiting
    // a full extra period.
    return;
  }
  lastTelemetryRefreshMs_ = nowMs;
  // Holdover maintenance runs at this slow cadence (never per loop iteration).
  // maintain() fast-exits on a couple of integer compares while PPS is fresh.
  if (enableClockHoldoverMaintenance_) {
    const uint64_t startedUs = nowMonotonicUs();
    clock_.maintain(nowMonotonicUs());
    stats_.lastHoldoverMaintenanceDurationUs = static_cast<uint32_t>(nowMonotonicUs() - startedUs);
  }
  // Transport-health telemetry, sampled here and nowhere else. IUplinkTransport
  // ::linkRssiDbm() defaults to 0 and HttpFramePublisher (CYW43) deliberately
  // keeps that default: calling cyw43_wifi_get_rssi() from this loop with BLE
  // scanning enabled hung the node until the 16 s watchdog fired, every ~30 s
  // (bench 2026-11-23, docs/pico2w_cyw43_capacity_results.md). The ESP
  // transport reads a cached association record and answers immediately.
  stats_.wifiRssiDbm = publisher_.linkRssiDbm();
  stats_.heapFreeBytes = freeHeapBytes();
}

void NodeRunner::onPublishSuccess() {
  stats_.framesPublished += activePublishBatchSize_;
  stats_.consecutivePublishFailures = 0;
  stats_.lastPublishFailureStage = PublishFailureStage::kNone;
  stats_.lastPublishLwipError = 0;
  nextPublishAttemptMs_ = 0;
  clearActivePublishBatch();
}

void NodeRunner::onPublishFailure(const PublishResult& result, uint32_t nowMs) {
  ++stats_.publishErrors;
  ++stats_.consecutivePublishFailures;
  // Nothing was sent, so the server cannot have any of this batch and waiting
  // costs nothing: keep it, without spending the retry budget that protects the
  // queue from a batch the server may already have or will never accept.
  activeBatchHeld_ = result.linkFailedBeforeSending;
  if (activeBatchHeld_) {
    ++stats_.heldPublishAttempts;
  } else {
    ++activeBatchAttempts_;
  }
  lastAudioTransportFailureMs_ = nowMs;
  stats_.lastPublishFailureStage = result.failureStage;
  stats_.lastPublishLwipError = result.lwipError;

  switch (result.failureStage) {
    case PublishFailureStage::kDns:
      ++stats_.publishDnsFailures;
      break;
    case PublishFailureStage::kTimeout:
      ++stats_.publishTimeoutFailures;
      break;
    case PublishFailureStage::kWiFiDisconnected:
      ++stats_.publishWifiDownFailures;
      break;
    case PublishFailureStage::kConnect:
    case PublishFailureStage::kRecv:
    case PublishFailureStage::kSend:
      ++stats_.publishConnectOrResetFailures;
      break;
    default:
      break;
  }

  uint32_t backoffMs = adaptivePublishBackoffMs();
  if (publishFailureBackoffMs_ > 0 && backoffMs < publishFailureBackoffMs_) {
    backoffMs = publishFailureBackoffMs_;
  }
  // A deep queue is no reason to hurry when the link itself is refusing work: the
  // bypass turned an outage into a loop of instant failures.
  if (!activeBatchHeld_ && shouldBypassAdaptiveBackoff()) {
    backoffMs = 0;
  }
  nextPublishAttemptMs_ = backoffMs > 0 ? (nowMs + backoffMs) : 0;

  const uint64_t firstSequence =
      activePublishBatchSize_ > 0 ? activePublishPackets_[0].sequence : 0;
  std::printf(
      "[node] publish failed status=%d stage=%u lwip=%d seq=%" PRIu64
      " batch=%lu queue=%u backoff_ms=%lu\n",
      result.statusCode,
      static_cast<unsigned>(result.failureStage),
      static_cast<int>(result.lwipError),
      firstSequence,
      static_cast<unsigned long>(activePublishBatchSize_),
      static_cast<unsigned>(effectiveQueueDepth()),
      static_cast<unsigned long>(backoffMs));

  // Losing audio beats falling permanently behind: after the batch has used up
  // its retry budget, discard it so the next publish assembles a fresh batch
  // from the live queue instead of re-sending stale packets forever. Held
  // batches do not get here; discardExpiredHeldBatch() limits those by age.
  if (activeBatchAttempts_ > publishBatchMaxRetries_) {
    ++stats_.discardedBatches;
    clearActivePublishBatch();  // also resets activeBatchAttempts_
  }
  stats_.queueDepth = effectiveQueueDepth();
}

void NodeRunner::pumpPublisher() {
  PublishResult result = {};
  if (publisher_.pollPublish(result)) {
    stats_.lastPublishStatus = result.statusCode;
    recordLatencySample(
        result.latencyMs,
        stats_.publishLatencyLastMs,
        stats_.publishLatencyEwmaMs,
        stats_.publishLatencyMaxMs);
    stats_.bytesSent += result.bytesAcked;
    if (result.uploadComplete) {
      recordLatencySample(
          result.uploadMs,
          stats_.publishUploadLastMs,
          stats_.publishUploadEwmaMs,
          stats_.publishUploadMaxMs);
      recordLatencySample(
          result.serverWaitMs,
          stats_.publishServerWaitLastMs,
          stats_.publishServerWaitEwmaMs,
          stats_.publishServerWaitMaxMs);
    }
    if (result.ok) {
      onPublishSuccess();
    } else {
      onPublishFailure(result, nowMonotonicMs());
    }
  }
  startNextPublishIfPossible();
}

void NodeRunner::startNextPublishIfPossible() {
  if (publisher_.publishInProgress()) {
    return;
  }
  const uint32_t nowMs = nowMonotonicMs();
  if (nextPublishAttemptMs_ > 0 && !deadlineReached(nowMs, nextPublishAttemptMs_)) {
    stats_.lastPublishStatus = kPublishStatusSkippedForBackoff;
    stats_.queueDepth = effectiveQueueDepth();
    return;
  }

  discardExpiredHeldBatch(nowMonotonicUs());
  if (!fillActivePublishBatch()) {
    stats_.queueDepth = effectiveQueueDepth();
    return;
  }
  const uint64_t publishMonotonicUs = nowMonotonicUs();
  try {
    publishFrameScratch_.clear();
    publishEnvironmentScratch_.clear();
    for (size_t i = 0; i < activePublishBatchSize_; ++i) {
      publishFrameScratch_.push_back(buildFrameForPacket(activePublishPackets_[i], publishMonotonicUs));
      publishEnvironmentScratch_.push_back(
          activePublishPackets_[i].hasEnvironmentalSample
              ? &activePublishPackets_[i].environmentalSample
              : nullptr);
    }
  } catch (const std::bad_alloc&) {
    const PublishResult allocFailure = outOfMemoryFailure();
    stats_.lastPublishStatus = allocFailure.statusCode;
    onPublishFailure(allocFailure, nowMs);
    return;
  }
  PublishResult immediateResult = {};
  if (publisher_.beginBinaryStoreForwardPublish(
          descriptor_,
          publishFrameScratch_,
          publishEnvironmentScratch_,
          false,
          false,
          immediateResult)) {
    stats_.queueDepth = effectiveQueueDepth();
    return;
  }

  stats_.lastPublishStatus = immediateResult.statusCode;
  if (immediateResult.ok) {
    onPublishSuccess();
  } else {
    onPublishFailure(immediateResult, nowMs);
  }
  stats_.queueDepth = effectiveQueueDepth();
  stats_.ringFramesCapacity = audioSource_.ringFramesCapacity();
  stats_.ringFramesHighWater = audioSource_.ringFramesHighWater();
}

size_t NodeRunner::wireSamplesPerChannel(const std::vector<uint8_t>& wireBytes) const {
  return wireBytesPerSampleFrame_ > 0 ? wireBytes.size() / wireBytesPerSampleFrame_ : 0;
}

void NodeRunner::appendFrameChunkAsWireBytes(size_t firstInterleavedSample, size_t interleavedSampleCount) {
  if (frameBuffer24_ != nullptr) {
    appendInterleavedSigned24AsPcm24le(
        packetWireBytes_, frameBuffer24_ + firstInterleavedSample, interleavedSampleCount);
  } else {
    appendInterleavedPcm16AsWireBytes(packetWireBytes_, frameBuffer_ + firstInterleavedSample, interleavedSampleCount);
  }
}

void NodeRunner::processCapturedFrame(
    const AudioCaptureTimestamp& captureTimestamp,
    const EnvironmentalSample* environmentalPtr) {
  const uint8_t channels = audioSource_.channels();
  if (haveExpectedNextSampleIndex_ && captureTimestamp.startSampleIndex != expectedNextSampleIndex_) {
    ++stats_.packetContinuityViolations;
    std::printf(
        "[timing] audio continuity gap expected=%" PRIu64 " actual=%" PRIu64 " dropped_blocks=%u\n",
        expectedNextSampleIndex_,
        captureTimestamp.startSampleIndex,
        static_cast<unsigned>(captureTimestamp.droppedBlocksBeforeCapture));

    if (packetOpen_ && !packetWireBytes_.empty()) {
      const uint64_t packetEndSampleIndex = packetStartSampleIndex_ + wireSamplesPerChannel(packetWireBytes_);
      enqueueCurrentPacket(packetEndSampleIndex, environmentalPtr);
    } else {
      packetOpen_ = false;
      packetWireBytes_.clear();
      packetTargetEndSampleIndex_ = 0;
      packetStartMonotonicUs_ = 0;
    }
  }
  haveExpectedNextSampleIndex_ = true;
  expectedNextSampleIndex_ = captureTimestamp.endSampleIndex;

  size_t frameSampleOffset = 0;
  while (frameSampleOffset < audioSource_.frameSamples()) {
    const uint64_t chunkStartSampleIndex = captureTimestamp.startSampleIndex + frameSampleOffset;
    if (!packetOpen_) {
      packetOpen_ = true;
      packetStartSampleIndex_ = chunkStartSampleIndex;
      packetStartMonotonicUs_ =
          captureTimestamp.blockStartMonotonicUs +
          ((frameSampleOffset * 1000000ULL) / static_cast<uint64_t>(audioSource_.sampleRateHz()));
      // Compute the target end-sample-index ONCE at packet open from the
      // current anchor. Storing it as a sample index (not a UTC ns value)
      // makes packet length stable across NTP/GPS anchor jumps. The previous
      // design recomputed sampleIndexAtUtcNs() every iteration, which yielded
      // wildly different lengths after first lock and could cause runaway
      // accumulation or never-closing packets.
      const uint64_t startUtcNs = clock_.utcAtSampleIndex(packetStartSampleIndex_);
      packetTargetEndSampleIndex_ = clock_.sampleIndexAtUtcNs(nextUtcSecondBoundary(startUtcNs));
      if (packetTargetEndSampleIndex_ <= packetStartSampleIndex_) {
        // Degenerate clock state (e.g. anchor not initialized): fall back to a
        // one-second packet sized by nominal sample rate so the runner still
        // makes forward progress and the LED heartbeat stays healthy.
        packetTargetEndSampleIndex_ =
            packetStartSampleIndex_ + static_cast<uint64_t>(audioSource_.sampleRateHz());
      }
      // Cap the packet length so packetWireBytes_ never grows past
      // the reservation made in begin(). UTC-second alignment is preserved on
      // the common path (most seconds will fit under the cap); when a target
      // would overflow, we publish an early-truncated packet and the next
      // packet realigns to the following UTC second on its first chunk.
      if (maxPacketSamplesPerChannel_ > 0) {
        const uint64_t cappedEnd =
            packetStartSampleIndex_ + static_cast<uint64_t>(maxPacketSamplesPerChannel_);
        if (packetTargetEndSampleIndex_ > cappedEnd) {
          packetTargetEndSampleIndex_ = cappedEnd;
        }
      }
      packetWireBytes_.clear();
    }

    uint64_t packetEndSampleIndex = packetTargetEndSampleIndex_;
    if (packetEndSampleIndex <= chunkStartSampleIndex) {
      packetEndSampleIndex = chunkStartSampleIndex + 1ULL;
    }

    const uint64_t chunkSamplesUntilBoundary = packetEndSampleIndex - chunkStartSampleIndex;
    const size_t frameSamplesRemaining = audioSource_.frameSamples() - frameSampleOffset;
    const size_t chunkSamples =
        static_cast<size_t>(std::min<uint64_t>(chunkSamplesUntilBoundary, frameSamplesRemaining));
    appendFrameChunkAsWireBytes(
        frameSampleOffset * static_cast<size_t>(channels), chunkSamples * static_cast<size_t>(channels));
    frameSampleOffset += chunkSamples;

    if ((packetStartSampleIndex_ + wireSamplesPerChannel(packetWireBytes_)) >= packetEndSampleIndex) {
      enqueueCurrentPacket(packetEndSampleIndex, environmentalPtr);
      packetOpen_ = false;
      packetStartSampleIndex_ = packetEndSampleIndex;
      packetStartMonotonicUs_ = 0;
      packetTargetEndSampleIndex_ = 0;
    }
  }
}

void NodeRunner::drainAvailableAudioFrames() {
  if (!frameBufferReady()) {
    return;
  }

  bool drainedAnyFrame = false;
  while (true) {
    AudioCaptureTimestamp captureTimestamp = {};
    const bool frameOk = frameBuffer24_ != nullptr
        ? audioSource_.readFrame24Nonblocking(frameBuffer24_, audioSource_.frameSamples(), &captureTimestamp)
        : audioSource_.readFrameNonblocking(frameBuffer_, audioSource_.frameSamples(), &captureTimestamp);
    if (!frameOk) {
      break;
    }

    drainedAnyFrame = true;
    clock_.observeCapturedAudio(captureTimestamp);
    ++stats_.framesCaptured;
    stats_.framesDropped += captureTimestamp.droppedBlocksBeforeCapture;

    EnvironmentalSample environmental = {};
    const EnvironmentalSample* environmentalPtr = nullptr;
    if (environmentalSourceReady_ && environmentalSource_ != nullptr && environmentalSource_->read(environmental)) {
      environmentalPtr = &environmental;
      if (environmental.hasTemperatureC) {
        // Feed the shadow temperature model (3 field stores, no math).
        clock_.observeTemperature(
            static_cast<double>(environmental.temperatureC), nowMonotonicUs());
      }
    }
    processCapturedFrame(captureTimestamp, environmentalPtr);
  }

  if (!drainedAnyFrame) {
    sleepMs(1);
  }
}

void NodeRunner::loopOnce() {
  if (!frameBufferReady()) {
    return;
  }

  const uint32_t nowMs = nowMonotonicMs();
  const uint64_t drainStartedUs = nowMonotonicUs();
  recordLoopGap(drainStartedUs);
  drainAvailableAudioFrames();
  stats_.lastAudioDrainDurationUs = static_cast<uint32_t>(nowMonotonicUs() - drainStartedUs);
  const uint64_t publisherStartedUs = nowMonotonicUs();
  pumpPublisher();
  stats_.lastPublisherPumpDurationUs = static_cast<uint32_t>(nowMonotonicUs() - publisherStartedUs);
  refreshSlowTelemetry(nowMs);

  if (logEveryFrames_ > 0 &&
      stats_.framesCaptured != lastLoggedFrameCount_ &&
      (stats_.framesCaptured % logEveryFrames_) == 0) {
    lastLoggedFrameCount_ = stats_.framesCaptured;
    std::printf(
        "[node] blocks=%" PRIu64 " published=%" PRIu64 " dropped=%" PRIu64
        " continuity=%" PRIu64 " errors=%" PRIu64 " queue=%u overflows=%" PRIu64
        " discarded=%" PRIu64 " held=%" PRIu64 " loop_gap_max_ms=%u"
        " last_status=%d latency_ms=%u ewma_ms=%u max_ms=%u"
        " upload_ewma_ms=%u upload_max_ms=%u wait_ewma_ms=%u wait_max_ms=%u"
        " qhw=%u/%u sent_kb=%" PRIu64 " rssi=%d\n",
        stats_.framesCaptured,
        stats_.framesPublished,
        stats_.framesDropped,
        stats_.packetContinuityViolations,
        stats_.publishErrors,
        static_cast<unsigned>(stats_.queueDepth),
        stats_.queueOverflows,
        stats_.discardedBatches,
        stats_.heldPublishAttempts,
        static_cast<unsigned>(stats_.longestLoopGapUs / 1000u),
        stats_.lastPublishStatus,
        static_cast<unsigned>(stats_.publishLatencyLastMs),
        static_cast<unsigned>(stats_.publishLatencyEwmaMs),
        static_cast<unsigned>(stats_.publishLatencyMaxMs),
        static_cast<unsigned>(stats_.publishUploadEwmaMs),
        static_cast<unsigned>(stats_.publishUploadMaxMs),
        static_cast<unsigned>(stats_.publishServerWaitEwmaMs),
        static_cast<unsigned>(stats_.publishServerWaitMaxMs),
        static_cast<unsigned>(stats_.queueSlotsHighWater),
        static_cast<unsigned>(effectiveQueueCapacity()),
        stats_.bytesSent / 1024u,
        static_cast<int>(stats_.wifiRssiDbm));
  }
}

}  // namespace mmpr
