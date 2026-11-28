#pragma once

#include <cstddef>
#include <cstdint>

#include "hardware/uart.h"

#include "mmpr/GpsBaudScanSchedule.h"
#include "mmpr/GpsPositionFix.h"
#include "mmpr/GpsPpsTimerCapture.h"
#include "mmpr/NmeaSentenceParse.h"
#include "mmpr/NodeClock.h"
#include "mmpr/Types.h"

namespace mmpr {

struct GpsRuntimeStats {
  bool uartStarted = false;
  bool nmeaHealthy = false;
  bool hasFix = false;
  bool hasDateTime = false;
  bool ppsConfigured = false;
  bool ppsObserved = false;
  bool ppsEpochAligned = false;
  TimeQuality clockQuality = TimeQuality::kFreeRunning;
  uint8_t fixDimension = 0;
  uint32_t currentBaudRate = 0;
  uint32_t sentenceAgeMs = 0;
  uint32_t fixAgeMs = 0;
  uint32_t ppsAgeMs = 0;
  uint64_t uartBytesReceived = 0;
  uint64_t validSentences = 0;
  uint64_t invalidChecksumSentences = 0;
  uint64_t unsupportedSentences = 0;
};

struct NmeaGpsSourceConfig {
  uart_inst_t* uart = uart0;
  uint32_t baudRate = 9600;
  int txPin = -1;
  int rxPin = -1;
  int ppsPin = -1;
  GeoPoint fallbackGeoPosition = makeGeoPoint(0.0f, 0.0f, 0.0f);
  size_t maxBytesPerPoll = 128;
  uint32_t missingSentenceTimeoutMs = 5000;
  uint32_t staleFixTimeoutMs = 5000;
  uint32_t baudScanIntervalMs = 3000;
};

class NmeaGpsSource {
 public:
  explicit NmeaGpsSource(const NmeaGpsSourceConfig& config);

  bool begin();
  void bindAudioSource(IAudioSource* audioSource);
  void poll(NodeDescriptor& descriptor, NodeClock* clock = nullptr);

  bool healthy() const { return healthy_; }
  bool hasFix() const { return hasFix_; }
  GpsRuntimeStats stats() const;
  // Full-precision fix (f64 lat/lon, HDOP, satellites, GGA quality) for the
  // MMB3 0x0080 position_fix section. hasFix=false means unplaced: lat/lon are
  // zero, never the fallback point. GGA quality fields stay populated without
  // a fix while sentences are flowing.
  GpsPositionFix positionFix() const { return activePositionFix_; }

 private:
  void updateDescriptor(NodeDescriptor& descriptor) const;
  void ensurePpsCaptureStarted();
  void maybeScanBaudRate();
  void switchBaudRate(uint32_t baudRate);
  void consumePendingPps(NodeClock* clock);
  void consumeLine(const char* line, NodeClock* clock);
  void recordGgaQuality(const ParsedNmeaSentence& parsed);
  // Drops the active fix: legacy GeoPoint back to the configured fallback,
  // precise fix cleared. GGA quality fields are kept unless clearGgaQuality.
  void resetActivePositionToFallback(bool clearGgaQuality);

  NmeaGpsSourceConfig config_;
  char lineBuffer_[128] = {};
  size_t lineLength_ = 0;
  bool uartStarted_ = false;
  bool healthy_ = false;
  bool hasFix_ = false;
  bool hasDateTime_ = false;
  bool hasAltitude_ = false;
  bool haveSeenSentences_ = false;
  uint32_t currentBaudRate_ = 0;
  GpsBaudScanState baudScanState_ = {};
  uint64_t uartBytesReceived_ = 0;
  uint64_t validSentences_ = 0;
  uint64_t invalidChecksumSentences_ = 0;
  uint64_t unsupportedSentences_ = 0;
  bool ppsConfigured_ = false;
  bool haveUtcForNextPps_ = false;
  bool haveGsaFixType_ = false;
  uint8_t activeFixDimension_ = 0;
  uint8_t gsaFixType_ = 0;
  // Legacy f32 position for NodeDescriptor; always derived from
  // activePositionFix_ when a fix is held.
  GeoPoint activeGeoPosition_ = {};
  GpsPositionFix activePositionFix_ = {};
  uint64_t lastSentenceUs_ = 0;
  uint64_t lastFixUs_ = 0;
  uint64_t nextPpsUtcNs_ = 0;
  GpsPpsTimerCapture ppsCapture_;
  IAudioSource* audioSourceForPps_ = nullptr;
  bool loggedFirstSentence_ = false;
  bool loggedPpsCaptureState_ = false;
  bool loggedHealthyState_ = false;
  bool loggedFixState_ = false;
  bool loggedNoPpsFallback_ = false;
  bool loggedUartBytes_ = false;
  bool loggedInvalidNmeaChecksum_ = false;
  bool loggedUnsupportedNmeaSentence_ = false;
  bool haveAlignedPpsEpoch_ = false;
  bool ppsSignalCurrentlyObserved_ = false;
  uint32_t lastAppliedPpsEdgeCount_ = 0;
  uint64_t lastPpsEdgeUs_ = 0;
  uint64_t ppsUtcLabelValidAfterMonotonicUs_ = 0;
};

}  // namespace mmpr
