#pragma once

#include <cstddef>
#include <cstdint>

// GPS UART baud auto-scan decision, split out of NmeaGpsSource so it can be
// host-tested (no pico headers). NmeaGpsSource applies the returned rate with
// uart_set_baudrate.
//
// Behaviour: while no valid NMEA has been decoded (and no fix is held), every
// `scanIntervalMs` the scanner advances one step through the cycle
//   [configured baud, 38400, 9600, 115200]
// skipping any rate equal to the one currently applied. As soon as one valid
// sentence arrives the stream is healthy and scanning stops at that rate. So a
// node configured for 38400 still locks onto a 9600 board within ~2 intervals.

namespace mmpr {

// u-blox M10 default (38400), common carrier boards / older modules (9600),
// and high-rate configured receivers (115200).
constexpr uint32_t kGpsBaudScanCandidates[] = {38400, 9600, 115200};
constexpr size_t kGpsBaudScanCandidateCount = sizeof(kGpsBaudScanCandidates) / sizeof(kGpsBaudScanCandidates[0]);
constexpr uint64_t kGpsBaudScanUsPerMs = 1000ULL;

struct GpsBaudScanState {
  // Position in the cycle; 0 = the configured baud, i>0 = candidate i-1.
  uint32_t cycleIndex = 0;
  // Monotonic time of the last scan step (or of begin()); 0 = never.
  uint64_t lastScanUs = 0;
};

struct GpsBaudScanInput {
  uint32_t configuredBaudRate = 0;
  uint32_t currentBaudRate = 0;
  uint32_t scanIntervalMs = 0;  // 0 disables scanning
  bool nmeaStreamHealthy = false;
  bool hasFix = false;
  uint64_t nowUs = 0;
};

// Returns the baud rate to switch to, or 0 to stay on the current rate.
// Mutates `state` only when a scan step is due.
inline uint32_t nextGpsBaudScanRate(const GpsBaudScanInput& input, GpsBaudScanState& state) {
  if (input.scanIntervalMs == 0 || input.nmeaStreamHealthy || input.hasFix) {
    return 0;
  }
  const uint64_t intervalUs = static_cast<uint64_t>(input.scanIntervalMs) * kGpsBaudScanUsPerMs;
  if (state.lastScanUs > 0 && input.nowUs >= state.lastScanUs && (input.nowUs - state.lastScanUs) < intervalUs) {
    return 0;
  }
  state.lastScanUs = input.nowUs;

  const uint32_t cycleLength = static_cast<uint32_t>(kGpsBaudScanCandidateCount) + 1u;
  for (uint32_t attempt = 0; attempt < cycleLength; ++attempt) {
    const uint32_t candidate = (state.cycleIndex == 0)
        ? input.configuredBaudRate
        : kGpsBaudScanCandidates[(state.cycleIndex - 1u) % kGpsBaudScanCandidateCount];
    state.cycleIndex = (state.cycleIndex + 1u) % cycleLength;
    if (candidate != 0 && candidate != input.currentBaudRate) {
      return candidate;
    }
  }
  return 0;
}

}  // namespace mmpr
