#include "mmpr/EspC5Publisher.h"

#include "pico/time.h"

#include "mmpr/NodeProtocol.h"
#include "mmpr/UplinkFailure.h"

namespace mmpr {

namespace {
// Read a chunk at a time while draining the link; small enough to avoid
// starving other loopOnce() work if the C5 trickles bytes, large enough that
// a typical POST_STATUS frame (sync+header+5-byte payload+crc = 16 bytes)
// arrives in one or two reads.
constexpr size_t kResponseReadChunkBytes = 64;
// A POST_STATUS frame's minimum wire size: sync(1) + header(6) + payload(5) + crc(4).
constexpr size_t kMinPostStatusFrameBytes = 1 + kEspC5FrameHeaderSize + 5 + kEspC5FrameCrcSize;

// Translates a failed POST_STATUS into the failure names every uplink uses. The
// raw bridge code survives in lwipError, the transport-specific field.
PublishResult failureFromPostStatus(int32_t statusCode) {
  switch (statusCode) {
    case kEspC5BridgeStatusNoLink:
      return failedBeforeSending(PublishFailureStage::kWiFiDisconnected, statusCode);
    case kEspC5BridgeStatusConnectFailed:
      return failedBeforeSending(PublishFailureStage::kConnect, statusCode);
    case kEspC5BridgeStatusBusy:
      // The bridge discards a frame it calls busy without attempting the POST.
      return failedBeforeSending(PublishFailureStage::kTimeout, statusCode);
    case kEspC5BridgeStatusDeadline:
      return failedAfterSending(PublishFailureStage::kTimeout, statusCode);
    default:
      break;
  }
  if (statusCode <= 0) {
    return failedAfterSending(PublishFailureStage::kRecv, statusCode);
  }
  PublishResult rejected = {};
  rejected.statusCode = statusCode;
  rejected.failureStage = failureStageForRejectedHttpStatus(statusCode);
  return rejected;
}
}  // namespace

EspC5Publisher::EspC5Publisher(const char* ingestPath,
                               SpiHostLink& link,
                               uint32_t bridgePostDeadlineMs,
                               uint32_t hostResponseTimeoutMs)
    : link_(link),
      endpointUrl_(std::string("spi://esp32c5") + (ingestPath != nullptr ? ingestPath : "")),
      ingestPath_(ingestPath != nullptr ? ingestPath : ""),
      bridgePostDeadlineMs_(bridgePostDeadlineMs),
      hostResponseTimeoutMs_(hostResponseTimeoutMs > bridgePostDeadlineMs + kEspC5MinHostTimeoutMarginMs
                                 ? hostResponseTimeoutMs
                                 : bridgePostDeadlineMs + kEspC5MinHostTimeoutMarginMs) {}

uint16_t EspC5Publisher::allocateSeq() {
  const uint16_t seq = nextSeq_;
  // Skip 0: reserved as "no sequence" in case a future frame type wants that.
  nextSeq_ = static_cast<uint16_t>(nextSeq_ + 1);
  if (nextSeq_ == 0) {
    nextSeq_ = 1;
  }
  return seq;
}

bool EspC5Publisher::beginBinaryStoreForwardPublish(
    const NodeDescriptor& node,
    const std::vector<AudioFrame>& frames,
    const std::vector<const EnvironmentalSample*>& environments,
    bool sortByToa,
    bool keepResponseBody,
    PublishResult& immediateResult) {
  immediateResult = {};
  if (state_ != State::kIdle) {
    immediateResult = alreadyInFlightFailure();
    return false;
  }
  if (frames.empty()) {
    immediateResult = encodingFailure();
    return false;
  }
  // Note: linkUp_ defaults to false because no LINK_STATUS producer exists
  // yet (see EspC5Frame.h) -- we deliberately don't gate publish on it, so an
  // "unknown" link state behaves as "assume up"; a real down-link is caught
  // by the response timeout in tryDecodeStatusResponse/pollPublish instead.

  std::vector<IngestPayloadParts> payloadParts;
  std::vector<const EnvironmentalSample*> environmentPtrs = environments;
  if (environmentPtrs.size() < frames.size()) {
    environmentPtrs.resize(frames.size(), nullptr);
  }

  std::string body;
  try {
    if (!buildBinaryStoreForwardPayloadParts(
            node,
            frames.data(),
            environmentPtrs.data(),
            frames.size(),
            sortByToa,
            payloadParts)) {
      immediateResult = encodingFailure();
      return false;
    }

    size_t bodySize = 0;
    for (size_t i = 0; i < frames.size(); ++i) {
      bodySize += payloadParts[i].prefix.size() + payloadParts[i].encodedAudioBytes + payloadParts[i].suffix.size();
    }
    body.reserve(bodySize);
    for (size_t i = 0; i < frames.size(); ++i) {
      const IngestPayloadParts& part = payloadParts[i];
      body.append(part.prefix);
      if (part.encodedAudioBytes > 0) {
        if (frames[i].interleavedSamples == nullptr) {
          immediateResult = encodingFailure();
          return false;
        }
        body.append(reinterpret_cast<const char*>(frames[i].interleavedSamples), part.encodedAudioBytes);
      }
      body.append(part.suffix);
    }
  } catch (const std::bad_alloc&) {
    immediateResult = outOfMemoryFailure();
    return false;
  }

  const uint16_t seq = allocateSeq();
  inFlightFrame_.clear();
  try {
    encodeDataPostFrame(seq, bridgePostDeadlineMs_, ingestPath_, body, inFlightFrame_);
  } catch (const std::bad_alloc&) {
    inFlightFrame_.clear();
    immediateResult = outOfMemoryFailure();
    return false;
  }
  // Free the body before the blocking SPI transfer: the encoded frame already
  // holds a copy, and two batch-sized buffers at once is avoidable heap peak.
  std::string().swap(body);

  inFlightSeq_ = seq;
  keepResponseBody_ = keepResponseBody;
  requestStartedMs_ = to_ms_since_boot(get_absolute_time());
  sendInFlightFrame();
  return true;  // started; caller polls via pollPublish
}

void EspC5Publisher::sendInFlightFrame() {
  rxAccumulator_.clear();
  attemptStartedMs_ = to_ms_since_boot(get_absolute_time());
  link_.sendFrame(inFlightFrame_);
  // Over the bridge "upload" is the SPI transfer only; Wi-Fi upload and the
  // server both land in serverWaitMs. LINK_STATUS separates those.
  uploadMs_ = to_ms_since_boot(get_absolute_time()) - attemptStartedMs_;
  uploadComplete_ = true;
  state_ = State::kAwaitingStatus;
}

void EspC5Publisher::fillTiming(PublishResult& result, uint32_t nowMs) const {
  result.latencyMs = nowMs - requestStartedMs_;
  result.uploadComplete = uploadComplete_;
  result.uploadMs = uploadMs_;
  const uint32_t attemptElapsedMs = nowMs - attemptStartedMs_;
  result.serverWaitMs = attemptElapsedMs > uploadMs_ ? attemptElapsedMs - uploadMs_ : 0;
  result.bytesAcked = result.ok ? static_cast<uint32_t>(inFlightFrame_.size()) : 0;
}

void EspC5Publisher::finishPublish() {
  state_ = State::kIdle;
  rxAccumulator_.clear();
  std::vector<uint8_t>().swap(inFlightFrame_);
  uploadComplete_ = false;
  uploadMs_ = 0;
}

bool EspC5Publisher::tryDecodeStatusResponse(PublishResult& result) {
  // Drain whatever bytes the link has ready right now. Real SPI response
  // timing (how many bytes arrive per read, how promptly wakePin asserts) is
  // hardware-dependent and unverified without a bench; this loop is written
  // to tolerate an arbitrary drip-feed rather than assuming a whole frame
  // lands in one shot.
  while (link_.responseReady() && rxAccumulator_.size() < kEspC5FrameMaxPayloadBytes) {
    const size_t before = rxAccumulator_.size();
    link_.readResponse(rxAccumulator_, kResponseReadChunkBytes);
    if (rxAccumulator_.size() == before) {
      break;  // link had nothing more to give this poll despite wakePin
    }
    if (rxAccumulator_.size() >= kMinPostStatusFrameBytes) {
      break;  // enough for a decode attempt; don't over-read past this frame
    }
  }

  while (!rxAccumulator_.empty()) {
    EspC5Frame frame;
    size_t consumed = 0;
    const EspC5DecodeStatus status = decodeEspC5Frame(rxAccumulator_.data(), rxAccumulator_.size(), frame, consumed);

    switch (status) {
      case EspC5DecodeStatus::kBadSync:
        // Resync: drop one byte of noise and keep looking within this buffer.
        rxAccumulator_.erase(rxAccumulator_.begin());
        continue;

      case EspC5DecodeStatus::kCrcMismatch: {
        // A full-length frame arrived but failed its integrity check. Drop it
        // and report failure rather than silently retrying forever.
        result = failedAfterSending(PublishFailureStage::kResponseParse);
        fillTiming(result, to_ms_since_boot(get_absolute_time()));
        return true;
      }

      case EspC5DecodeStatus::kBadLength: {
        result = failedAfterSending(PublishFailureStage::kResponseParse);
        fillTiming(result, to_ms_since_boot(get_absolute_time()));
        return true;
      }

      case EspC5DecodeStatus::kIncomplete:
        return false;  // wait for more bytes / another poll

      case EspC5DecodeStatus::kOk: {
        rxAccumulator_.erase(rxAccumulator_.begin(), rxAccumulator_.begin() + static_cast<long>(consumed));

        if (frame.type == EspC5FrameType::kLinkStatus) {
          LinkStatusPayload linkStatus;
          if (decodeLinkStatusPayload(frame.payload, linkStatus)) {
            applyLinkStatus(linkStatus);
          }
          continue;  // not the response we're waiting on; keep draining
        }

        if (frame.type != EspC5FrameType::kPostStatus || frame.seq != inFlightSeq_) {
          continue;  // stale/foreign frame; discard and keep looking
        }

        bool ok = false;
        int32_t statusCode = -1;
        if (!decodePostStatusPayload(frame.payload, ok, statusCode)) {
          result = failedAfterSending(PublishFailureStage::kResponseParse);
          fillTiming(result, to_ms_since_boot(get_absolute_time()));
          return true;
        }

        if (!ok && statusCode == kEspC5BridgeStatusBusy) {
          // Backpressure: the bridge discarded the frame unattempted. Signal
          // the caller to resend rather than resolving the publish as failed.
          result.statusCode = kEspC5BridgeStatusBusy;
          return false;
        }

        if (ok) {
          result.ok = true;
          result.statusCode = statusCode;
        } else {
          result = failureFromPostStatus(statusCode);
        }
        fillTiming(result, to_ms_since_boot(get_absolute_time()));
        return true;
      }
    }
  }

  return false;
}

bool EspC5Publisher::pollPublish(PublishResult& result) {
  result = {};

  if (state_ == State::kIdle) {
    return false;
  }

  if (backgroundPollCallback_ != nullptr) {
    backgroundPollCallback_(backgroundPollContext_);
  }

  uint32_t nowMs = to_ms_since_boot(get_absolute_time());

  if (state_ == State::kBusyBackoff) {
    if (nowMs - busyBackoffStartedMs_ < kBusyResendDelayMs) {
      return false;
    }
    ++busyResendsTotal_;
    sendInFlightFrame();
    return false;
  }

  if (tryDecodeStatusResponse(result)) {
    if (!keepResponseBody_) {
      result.responseBody.clear();
    }
    finishPublish();
    return true;
  }

  nowMs = to_ms_since_boot(get_absolute_time());
  if (result.statusCode == kEspC5BridgeStatusBusy) {
    // Keep resending while the publish is younger than one host timeout; past
    // that the bridge is wedged rather than briefly full, so fail the publish
    // and let NodeRunner's queue accounting record the loss.
    if (nowMs - requestStartedMs_ < hostResponseTimeoutMs_) {
      result = {};
      result.statusCode = -1;
      busyBackoffStartedMs_ = nowMs;
      state_ = State::kBusyBackoff;
      return false;
    }
    result = failureFromPostStatus(kEspC5BridgeStatusBusy);
    fillTiming(result, nowMs);
    finishPublish();
    return true;
  }

  // Per attempt: a busy resend gets a full window, because the bridge starts
  // a fresh postDeadlineMs for it.
  if (nowMs - attemptStartedMs_ >= hostResponseTimeoutMs_) {
    // No reply at all: the bridge may still have completed the POST.
    result = failedAfterSending(PublishFailureStage::kTimeout);
    fillTiming(result, nowMs);
    finishPublish();
    return true;
  }

  return false;
}

bool EspC5Publisher::publishInProgress() const {
  return state_ != State::kIdle;
}

void EspC5Publisher::cancelPublish() {
  finishPublish();
}

void EspC5Publisher::setBackgroundPollCallback(BackgroundPollCallback callback, void* context) {
  backgroundPollCallback_ = callback;
  backgroundPollContext_ = context;
}

void EspC5Publisher::applyLinkStatus(const LinkStatusPayload& status) {
  linkUp_ = status.linkUp;
  lastRssiDbm_ = status.rssiDbm;
  lastLinkStatus_ = status;
}

}  // namespace mmpr
