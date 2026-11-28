#include "mmpr/NmeaGpsSource.h"

#include <cstdio>

#include "hardware/gpio.h"
#include "pico/time.h"

namespace mmpr {
namespace {

constexpr const char* kGpsSignalMissing = "missing";
constexpr const char* kGpsSignalNoFix = "no_fix";
constexpr const char* kGpsSignalFix2d = "fix_2d";
constexpr const char* kGpsSignalFix3d = "fix_3d";
constexpr const char* kGpsPositionSourceFallback = "fallback_static";
constexpr const char* kGpsPositionSourceUart = "gps_nmea_uart";

constexpr uint64_t kUsPerMs = 1000ULL;
constexpr uint64_t kNsPerSecond = 1000000000ULL;
constexpr uint64_t kPpsFallbackTimeoutUs = 3000000ULL;
// UART-delivered NMEA time-of-day trails the actual UTC instant because the
// sentence has to be serialized on-wire before we parse it. Use a fixed
// correction in no-PPS mode so the fallback discipline does not carry a
// systematic ~100-200 ms late bias. PPS remains the high-precision path.
constexpr uint64_t kNmeaSerialLatencyUs = 150000ULL;
}  // namespace

NmeaGpsSource::NmeaGpsSource(const NmeaGpsSourceConfig& config)
    : config_(config), activeGeoPosition_(config.fallbackGeoPosition) {}

GpsRuntimeStats NmeaGpsSource::stats() const {
  const uint64_t nowUs = time_us_64();
  auto ageMs = [nowUs](uint64_t timestampUs) -> uint32_t {
    if (timestampUs == 0 || nowUs < timestampUs) {
      return UINT32_MAX;
    }
    const uint64_t age = (nowUs - timestampUs) / kUsPerMs;
    return age > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(age);
  };

  GpsRuntimeStats out = {};
  out.uartStarted = uartStarted_;
  out.nmeaHealthy = healthy_;
  out.hasFix = hasFix_;
  out.hasDateTime = hasDateTime_;
  out.ppsConfigured = ppsConfigured_;
  out.ppsObserved = ppsSignalCurrentlyObserved_;
  out.ppsEpochAligned = haveAlignedPpsEpoch_;
  out.fixDimension = activeFixDimension_;
  out.currentBaudRate = currentBaudRate_;
  out.sentenceAgeMs = ageMs(lastSentenceUs_);
  out.fixAgeMs = ageMs(lastFixUs_);
  out.ppsAgeMs = ageMs(lastPpsEdgeUs_);
  out.uartBytesReceived = uartBytesReceived_;
  out.validSentences = validSentences_;
  out.invalidChecksumSentences = invalidChecksumSentences_;
  out.unsupportedSentences = unsupportedSentences_;
  return out;
}

bool NmeaGpsSource::begin() {
  currentBaudRate_ = config_.baudRate;
  uart_init(config_.uart, currentBaudRate_);
  gpio_set_function(config_.txPin, GPIO_FUNC_UART);
  gpio_set_function(config_.rxPin, GPIO_FUNC_UART);
  gpio_pull_up(config_.rxPin);

  // Do not claim PPS PIO/IRQ resources until a GPS receiver is actually
  // speaking NMEA. With no receiver attached, an exposed PPS pin can be noisy
  // enough to create an IRQ storm before the node reaches the audio loop.
  ppsConfigured_ = false;

  uartStarted_ = true;
  healthy_ = false;
  hasFix_ = false;
  hasDateTime_ = false;
  hasAltitude_ = false;
  haveSeenSentences_ = false;
  haveUtcForNextPps_ = false;
  haveGsaFixType_ = false;
  activeFixDimension_ = 0;
  gsaFixType_ = 0;
  baudScanState_ = {};
  baudScanState_.lastScanUs = time_us_64();
  uartBytesReceived_ = 0;
  validSentences_ = 0;
  invalidChecksumSentences_ = 0;
  unsupportedSentences_ = 0;
  resetActivePositionToFallback(true);
  lineLength_ = 0;
  lastSentenceUs_ = 0;
  lastFixUs_ = 0;
  nextPpsUtcNs_ = 0;
  loggedFirstSentence_ = false;
  loggedPpsCaptureState_ = false;
  loggedHealthyState_ = false;
  loggedFixState_ = false;
  loggedNoPpsFallback_ = false;
  loggedUartBytes_ = false;
  loggedInvalidNmeaChecksum_ = false;
  loggedUnsupportedNmeaSentence_ = false;
  haveAlignedPpsEpoch_ = false;
  ppsSignalCurrentlyObserved_ = false;
  lastAppliedPpsEdgeCount_ = 0;
  lastPpsEdgeUs_ = 0;
  ppsUtcLabelValidAfterMonotonicUs_ = 0;
  return true;
}

void NmeaGpsSource::bindAudioSource(IAudioSource* audioSource) {
  audioSourceForPps_ = audioSource;
  if (!ppsConfigured_) {
    return;
  }
  ppsCapture_.bindAudioSource(audioSource);
}

void NmeaGpsSource::ensurePpsCaptureStarted() {
  if (ppsConfigured_ || config_.ppsPin < 0) {
    return;
  }

  ppsConfigured_ = ppsCapture_.begin(config_.ppsPin);
  if (ppsConfigured_ && audioSourceForPps_ != nullptr) {
    ppsCapture_.bindAudioSource(audioSourceForPps_);
  }

  if (!loggedPpsCaptureState_) {
    loggedPpsCaptureState_ = true;
    if (ppsConfigured_) {
      std::printf("[gps] PPS capture armed on GP%d after NMEA detected\n", config_.ppsPin);
    } else {
      std::printf("[gps] PPS capture unavailable on GP%d; using NMEA/NTP fallback\n", config_.ppsPin);
    }
  }
}

void NmeaGpsSource::switchBaudRate(uint32_t baudRate) {
  if (baudRate == 0 || baudRate == currentBaudRate_) {
    return;
  }
  currentBaudRate_ = uart_set_baudrate(config_.uart, baudRate);
  lineLength_ = 0;
  std::printf("[gps] scanning UART baud=%lu for NMEA\n", static_cast<unsigned long>(currentBaudRate_));
}

void NmeaGpsSource::maybeScanBaudRate() {
  GpsBaudScanInput input;
  input.configuredBaudRate = config_.baudRate;
  input.currentBaudRate = currentBaudRate_;
  input.scanIntervalMs = config_.baudScanIntervalMs;
  input.nmeaStreamHealthy = healthy_;
  input.hasFix = hasFix_;
  input.nowUs = time_us_64();
  const uint32_t nextBaudRate = nextGpsBaudScanRate(input, baudScanState_);
  if (nextBaudRate != 0) {
    switchBaudRate(nextBaudRate);
  }
}

void NmeaGpsSource::recordGgaQuality(const ParsedNmeaSentence& parsed) {
  activePositionFix_.hasHorizontalDilution = parsed.hasHorizontalDilution;
  activePositionFix_.horizontalDilutionOfPrecision = parsed.horizontalDilutionOfPrecision;
  activePositionFix_.hasSatellitesUsed = parsed.hasSatellitesUsed;
  activePositionFix_.satellitesUsed = parsed.satellitesUsed;
  activePositionFix_.hasGgaFixQuality = parsed.hasGgaFixQuality;
  activePositionFix_.ggaFixQuality = parsed.ggaFixQuality;
}

void NmeaGpsSource::resetActivePositionToFallback(bool clearGgaQuality) {
  activeGeoPosition_ = config_.fallbackGeoPosition;
  const GpsPositionFix previousFix = activePositionFix_;
  activePositionFix_ = {};
  if (!clearGgaQuality) {
    activePositionFix_.hasHorizontalDilution = previousFix.hasHorizontalDilution;
    activePositionFix_.horizontalDilutionOfPrecision = previousFix.horizontalDilutionOfPrecision;
    activePositionFix_.hasSatellitesUsed = previousFix.hasSatellitesUsed;
    activePositionFix_.satellitesUsed = previousFix.satellitesUsed;
    activePositionFix_.hasGgaFixQuality = previousFix.hasGgaFixQuality;
    activePositionFix_.ggaFixQuality = previousFix.ggaFixQuality;
  }
}

void NmeaGpsSource::poll(NodeDescriptor& descriptor, NodeClock* clock) {
  if (!uartStarted_) {
    updateDescriptor(descriptor);
    return;
  }

  consumePendingPps(clock);

  size_t bytesConsumed = 0;
  while (uart_is_readable(config_.uart) && bytesConsumed < config_.maxBytesPerPoll) {
    const char byte = static_cast<char>(uart_getc(config_.uart));
    ++bytesConsumed;
    ++uartBytesReceived_;
    if (!loggedUartBytes_) {
      loggedUartBytes_ = true;
      std::printf("[gps] UART bytes received on GP%d; waiting for valid NMEA sentences\n", config_.rxPin);
    }
    if (byte == '\r') {
      continue;
    }
    if (byte == '\n') {
      lineBuffer_[lineLength_] = '\0';
      if (lineLength_ > 0) {
        consumeLine(lineBuffer_, clock);
      }
      lineLength_ = 0;
      continue;
    }

    if (lineLength_ + 1 < sizeof(lineBuffer_)) {
      lineBuffer_[lineLength_++] = byte;
    } else {
      lineLength_ = 0;
    }
  }

  const uint64_t nowUs = time_us_64();
  const uint64_t sentenceAgeUs = (lastSentenceUs_ > 0) ? (nowUs - lastSentenceUs_) : UINT64_MAX;
  const uint64_t fixAgeUs = (lastFixUs_ > 0) ? (nowUs - lastFixUs_) : UINT64_MAX;
  const bool ppsRecentlyObserved =
      ppsConfigured_ &&
      lastPpsEdgeUs_ > 0 &&
      nowUs >= lastPpsEdgeUs_ &&
      (nowUs - lastPpsEdgeUs_) <= kPpsFallbackTimeoutUs;
  if (ppsConfigured_ && ppsSignalCurrentlyObserved_ && !ppsRecentlyObserved) {
    ppsSignalCurrentlyObserved_ = false;
    haveAlignedPpsEpoch_ = false;
    std::printf("[gps] PPS signal stale; falling back to NMEA/NTP discipline until edges resume\n");
  }

  if (!haveSeenSentences_ || sentenceAgeUs > (static_cast<uint64_t>(config_.missingSentenceTimeoutMs) * kUsPerMs)) {
    healthy_ = false;
    hasFix_ = false;
    hasAltitude_ = false;
    hasDateTime_ = false;
    haveUtcForNextPps_ = false;
    haveAlignedPpsEpoch_ = false;
    ppsUtcLabelValidAfterMonotonicUs_ = 0;
    activeFixDimension_ = 0;
    haveGsaFixType_ = false;
    gsaFixType_ = 0;
    resetActivePositionToFallback(true);
  } else if (hasFix_ && fixAgeUs > (static_cast<uint64_t>(config_.staleFixTimeoutMs) * kUsPerMs)) {
    hasFix_ = false;
    hasAltitude_ = false;
    haveUtcForNextPps_ = false;
    haveAlignedPpsEpoch_ = false;
    ppsUtcLabelValidAfterMonotonicUs_ = 0;
    activeFixDimension_ = 0;
    haveGsaFixType_ = false;
    gsaFixType_ = 0;
    // Sentences are still flowing, so the last GGA's satellites/HDOP remain
    // a truthful description of the receiver.
    resetActivePositionToFallback(false);
  }

  if (haveSeenSentences_ && !loggedFirstSentence_) {
    std::printf("[gps] received first NMEA sentence on uart\n");
    loggedFirstSentence_ = true;
  }

  if (healthy_ != loggedHealthyState_) {
    loggedHealthyState_ = healthy_;
    if (healthy_) {
      std::printf("[gps] sentence stream healthy\n");
    } else {
      std::printf("[gps] sentence stream missing; using fallback position\n");
    }
  }

  if (hasFix_ != loggedFixState_) {
    loggedFixState_ = hasFix_;
    if (hasFix_) {
      std::printf(
          "[gps] fix acquired dim=%u lat=%.6f lon=%.6f alt=%.1f\n",
          static_cast<unsigned>(activeFixDimension_),
          static_cast<double>(activeGeoPosition_.lat),
          static_cast<double>(activeGeoPosition_.lon),
          static_cast<double>(activeGeoPosition_.altM));
    } else {
      std::printf("[gps] no active fix; position source reverted to fallback\n");
    }
  }

  maybeScanBaudRate();
  updateDescriptor(descriptor);
}

void NmeaGpsSource::consumePendingPps(NodeClock* clock) {
  if (!ppsConfigured_) {
    return;
  }

  GpsPpsCaptureEvent ppsEvent = {};
  if (clock == nullptr || !hasFix_ || !haveUtcForNextPps_) {
    while (ppsCapture_.consumeNext(ppsEvent)) {
      lastPpsEdgeUs_ = time_us_64();
      if (!ppsSignalCurrentlyObserved_) {
        ppsSignalCurrentlyObserved_ = true;
        loggedNoPpsFallback_ = false;
        std::printf("[gps] PPS edges observed; waiting for UTC sentence before locking\n");
      }
    }
    haveAlignedPpsEpoch_ = false;
    ppsUtcLabelValidAfterMonotonicUs_ = 0;
    return;
  }

  while (ppsCapture_.consumeNext(ppsEvent)) {
    if (!ppsSignalCurrentlyObserved_) {
      ppsSignalCurrentlyObserved_ = true;
      loggedNoPpsFallback_ = false;
      std::printf("[gps] PPS edges resumed; attempting GPS PPS discipline\n");
    }
    if (ppsUtcLabelValidAfterMonotonicUs_ > 0 &&
        ppsEvent.monotonicUs <= ppsUtcLabelValidAfterMonotonicUs_) {
      lastPpsEdgeUs_ = time_us_64();
      lastAppliedPpsEdgeCount_ = ppsEvent.edgeCount;
      haveAlignedPpsEpoch_ = false;
      std::printf(
          "[gps] discarded PPS edge=%u captured before UTC sentence; waiting for next PPS boundary\n",
          static_cast<unsigned>(ppsEvent.edgeCount));
      continue;
    }
    if (haveAlignedPpsEpoch_ &&
        ppsEvent.edgeCount > lastAppliedPpsEdgeCount_ &&
        ppsEvent.edgeCount != (lastAppliedPpsEdgeCount_ + 1u)) {
      const uint32_t skippedEdges = ppsEvent.edgeCount - lastAppliedPpsEdgeCount_ - 1u;
      nextPpsUtcNs_ += static_cast<uint64_t>(skippedEdges) * kNsPerSecond;
      std::printf(
          "[gps] skipped %u PPS edges before=%u current=%u; advancing UTC labeling\n",
          static_cast<unsigned>(skippedEdges),
          static_cast<unsigned>(lastAppliedPpsEdgeCount_),
          static_cast<unsigned>(ppsEvent.edgeCount));
    }
    clock->applyGpsPpsObservation(nextPpsUtcNs_, ppsEvent);
    haveAlignedPpsEpoch_ = true;
    lastAppliedPpsEdgeCount_ = ppsEvent.edgeCount;
    lastPpsEdgeUs_ = time_us_64();
    nextPpsUtcNs_ += kNsPerSecond;
  }
}

void NmeaGpsSource::updateDescriptor(NodeDescriptor& descriptor) const {
  if (hasFix_) {
    descriptor.hasGeoPosition = true;
    descriptor.geoPosition = activeGeoPosition_;
    descriptor.positionSource = kGpsPositionSourceUart;
    descriptor.gpsSignalStatus = (activeFixDimension_ >= 3) ? kGpsSignalFix3d : kGpsSignalFix2d;
    return;
  }

  descriptor.hasGeoPosition = true;
  descriptor.geoPosition = config_.fallbackGeoPosition;
  descriptor.positionSource = kGpsPositionSourceFallback;
  descriptor.gpsSignalStatus = healthy_ ? kGpsSignalNoFix : kGpsSignalMissing;
}

void NmeaGpsSource::consumeLine(const char* line, NodeClock* clock) {
  if (line == nullptr || line[0] != '$') {
    return;
  }

  if (!validateNmeaChecksum(line)) {
    ++invalidChecksumSentences_;
    if (!loggedInvalidNmeaChecksum_) {
      loggedInvalidNmeaChecksum_ = true;
      std::printf("[gps] ignoring NMEA-looking line with invalid checksum\n");
    }
    return;
  }

  ParsedNmeaSentence parsed = {};
  if (!parseNmeaSentence(line, parsed)) {
    ++unsupportedSentences_;
    if (!loggedUnsupportedNmeaSentence_) {
      loggedUnsupportedNmeaSentence_ = true;
      char header[8] = {};
      size_t headerLength = 0;
      for (const char* cursor = line + 1; *cursor != '\0' && *cursor != ',' && *cursor != '*'; ++cursor) {
        if (headerLength + 1 >= sizeof(header)) {
          break;
        }
        header[headerLength++] = *cursor;
      }
      std::printf("[gps] valid but unsupported NMEA sentence %s; waiting for GGA/RMC/GLL/GSA/ZDA\n", header);
    }
    return;
  }

  haveSeenSentences_ = true;
  healthy_ = true;
  ++validSentences_;
  lastSentenceUs_ = time_us_64();
  // GSA carries the receiver's authoritative 2D/3D classification but no
  // location; record it here and let the fix branch below apply it.
  if (parsed.hasGsaFixType) {
    if (parsed.gsaFixType >= 2) {
      gsaFixType_ = parsed.gsaFixType;
      haveGsaFixType_ = true;
    } else {
      // fixType 1 means the receiver reports no fix; drop the stale 2D/3D hint.
      haveGsaFixType_ = false;
      gsaFixType_ = 0;
    }
  }
  // Every GGA replaces the quality fields, so an emptied field clears instead
  // of leaving the previous sentence's value behind.
  if (parsed.isGgaSentence) {
    recordGgaQuality(parsed);
  }
  if (parsed.hasFix && parsed.hasLocation) {
    hasFix_ = true;
    activePositionFix_.hasFix = true;
    activePositionFix_.latitudeDeg = parsed.latitudeDeg;
    activePositionFix_.longitudeDeg = parsed.longitudeDeg;
    // Legacy f32 header field: precision loss is accepted there; the 0x0080
    // section carries the double.
    activeGeoPosition_.lat = static_cast<float>(parsed.latitudeDeg);
    activeGeoPosition_.lon = static_cast<float>(parsed.longitudeDeg);
    if (parsed.hasAltitude) {
      activeGeoPosition_.altM = parsed.altitudeMslM;
      activePositionFix_.altitudeMslM = parsed.altitudeMslM;
      hasAltitude_ = true;
    } else if (!hasAltitude_) {
      activeGeoPosition_.altM = config_.fallbackGeoPosition.altM;
    }
    activePositionFix_.hasAltitude = hasAltitude_;
    // Prefer GSA's authoritative 2D/3D report; otherwise infer from whether we
    // currently hold a real altitude. Never report a 3D fix while altitude is
    // still the static fallback, since downstream uses it as a z-baseline.
    uint8_t dimension = haveGsaFixType_ ? gsaFixType_ : (hasAltitude_ ? 3u : 2u);
    if (dimension >= 3u && !hasAltitude_) {
      dimension = 2u;
    }
    activeFixDimension_ = dimension;
    lastFixUs_ = lastSentenceUs_;
    activePositionFix_.fixDimension = dimension;
    activePositionFix_.fixMonotonicUs = lastFixUs_;
  } else if (parsed.hasFixDimension && !parsed.hasFix) {
    hasFix_ = false;
    activeFixDimension_ = 0;
    hasAltitude_ = false;
    haveGsaFixType_ = false;
    gsaFixType_ = 0;
    haveUtcForNextPps_ = false;
    haveAlignedPpsEpoch_ = false;
    ppsUtcLabelValidAfterMonotonicUs_ = 0;
    resetActivePositionToFallback(false);
  }

  // Only arm PPS once the receiver reports an active fix. Modules commonly
  // emit UART time/date before their PPS output is trustworthy; starting PPS
  // capture earlier lets a floating or pre-lock PPS line suppress the NMEA
  // fallback path and destabilize packet timestamps.
  if (hasFix_) {
    ensurePpsCaptureStarted();
  }

  if (parsed.hasUtcDateTime) {
    hasDateTime_ = true;
    const uint64_t sentenceMonotonicUs =
        lastSentenceUs_ > kNmeaSerialLatencyUs ? (lastSentenceUs_ - kNmeaSerialLatencyUs) : 0ULL;
    const bool ppsRecentlyObserved =
        hasFix_ &&
        ppsConfigured_ &&
        lastPpsEdgeUs_ > 0 &&
        lastSentenceUs_ >= lastPpsEdgeUs_ &&
        (lastSentenceUs_ - lastPpsEdgeUs_) <= kPpsFallbackTimeoutUs;
    const uint64_t parsedUtcNs = nmeaUtcToUnixEpochNs(
        parsed.year,
        parsed.month,
        parsed.day,
        parsed.hour,
        parsed.minute,
        parsed.second,
        parsed.millisecond);
    bool utcSentencePlausible = true;
    if (ppsConfigured_ && hasFix_) {
      if (utcSentencePlausible) {
        nextPpsUtcNs_ = (parsedUtcNs / kNsPerSecond + 1ULL) * kNsPerSecond;
        haveUtcForNextPps_ = true;
        ppsUtcLabelValidAfterMonotonicUs_ = lastSentenceUs_;
      }
    } else {
      haveUtcForNextPps_ = false;
      haveAlignedPpsEpoch_ = false;
      ppsUtcLabelValidAfterMonotonicUs_ = 0;
    }

    // Only trust NMEA UTC as an absolute time source once the receiver has an
    // active fix. In no-fix mode many modules still emit syntactically valid
    // RMC/ZDA date/time fields, but they can be stale or otherwise not tied to
    // the current epoch. Using them here makes fresh audio look "stale" on the
    // server because packets are timestamped minutes in the past.
    if (clock != nullptr && hasFix_ && utcSentencePlausible && !ppsRecentlyObserved) {
      if (ppsConfigured_ && !loggedNoPpsFallback_) {
        loggedNoPpsFallback_ = true;
        std::printf("[gps] PPS configured but no recent edge observed; using NMEA UTC fallback\n");
      }
      clock->applyNmeaUtcObservation(parsedUtcNs, sentenceMonotonicUs);
    }
  }
}

}  // namespace mmpr
