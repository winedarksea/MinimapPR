#pragma once

// One vocabulary for failed publishes, so NodeRunner's keep/discard decision and
// the server's failure counters mean the same thing on every uplink (Pico CYW43,
// ESP32-S3, ESP32-C5 bridge). Publishers build their failures here instead of
// choosing status codes themselves.
//
// statusCode > 0 is always the server's HTTP status. Negative codes:

#include <cstdint>

#include "mmpr/Types.h"

namespace mmpr {

inline constexpr int kPublishStatusWiFiDown = -1;
inline constexpr int kPublishStatusEncodingFailed = -2;
inline constexpr int kPublishStatusTransportFailed = -3;  // DNS, connect, send, reset
inline constexpr int kPublishStatusNoUsableReply = -4;    // timeout or malformed reply
inline constexpr int kPublishStatusSkippedForBackoff = -5;  // NodeRunner only
inline constexpr int kPublishStatusOutOfMemory = -6;
inline constexpr int kPublishStatusAlreadyInFlight = -7;

inline PublishResult makePublishFailure(
    int statusCode, PublishFailureStage stage, int32_t lwipError, bool linkFailedBeforeSending) {
  PublishResult result = {};
  result.ok = false;
  result.statusCode = statusCode;
  result.failureStage = stage;
  result.lwipError = lwipError;
  result.linkFailedBeforeSending = linkFailedBeforeSending;
  return result;
}

inline int statusCodeForStage(PublishFailureStage stage) {
  switch (stage) {
    case PublishFailureStage::kWiFiDisconnected:
      return kPublishStatusWiFiDown;
    case PublishFailureStage::kTimeout:
    case PublishFailureStage::kResponseParse:
      return kPublishStatusNoUsableReply;
    default:
      return kPublishStatusTransportFailed;
  }
}

// The link failed with no byte of the request handed to it: safe to hold.
inline PublishResult failedBeforeSending(PublishFailureStage stage, int32_t lwipError = 0) {
  return makePublishFailure(statusCodeForStage(stage), stage, lwipError, true);
}

// Some of the request may have reached the server, or we cannot tell.
inline PublishResult failedAfterSending(PublishFailureStage stage, int32_t lwipError = 0) {
  return makePublishFailure(statusCodeForStage(stage), stage, lwipError, false);
}

inline PublishResult wifiDownFailure() {
  return failedBeforeSending(PublishFailureStage::kWiFiDisconnected);
}

// Repeating these with the same batch cannot succeed on their own, so they are
// not "before sending" failures: NodeRunner must discard instead of holding.
// kResponseParse is the closest stage the MMB3 wire enum offers.
inline PublishResult encodingFailure() {
  return makePublishFailure(kPublishStatusEncodingFailed, PublishFailureStage::kResponseParse, 0, false);
}
inline PublishResult outOfMemoryFailure() {
  return makePublishFailure(kPublishStatusOutOfMemory, PublishFailureStage::kResponseParse, 0, false);
}
inline PublishResult invalidEndpointFailure() {
  return makePublishFailure(kPublishStatusTransportFailed, PublishFailureStage::kResponseParse, 0, false);
}
inline PublishResult alreadyInFlightFailure() {
  return makePublishFailure(kPublishStatusAlreadyInFlight, PublishFailureStage::kSend, 0, false);
}

// Stage for a non-2xx HTTP status. 499 is the ingest sidecar's "client went away
// mid-upload", which looks like a timeout from here.
inline PublishFailureStage failureStageForRejectedHttpStatus(int httpStatus) {
  if (httpStatus == 499) {
    return PublishFailureStage::kTimeout;
  }
  return httpStatus >= 500 ? PublishFailureStage::kRecv : PublishFailureStage::kResponseParse;
}

}  // namespace mmpr
