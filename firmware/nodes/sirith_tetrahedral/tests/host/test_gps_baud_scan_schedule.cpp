// Pins the existing GPS UART baud auto-scan (mmpr/GpsBaudScanSchedule.h, used
// by NmeaGpsSource::maybeScanBaudRate): cycle order, interval gating, skip of
// the current rate, and the stop conditions.
#include "mmpr/GpsBaudScanSchedule.h"

#include <cstdio>
#include <cstdlib>

namespace {

int failures = 0;

void check(bool value, const char* label) {
  if (!value) {
    ++failures;
    std::printf("FAIL %s\n", label);
  }
}

constexpr uint32_t kScanIntervalMs = 3000;
constexpr uint64_t kScanIntervalUs = kScanIntervalMs * 1000ULL;
constexpr uint64_t kBootUs = 1'000'000ULL;

// Mirrors NmeaGpsSource: begin() applies the configured rate and stamps the
// scan clock, then poll() calls the scheduler and applies a non-zero result.
struct SimulatedGpsUart {
  mmpr::GpsBaudScanState state;
  mmpr::GpsBaudScanInput input;

  SimulatedGpsUart(uint32_t configuredBaudRate) {
    input.configuredBaudRate = configuredBaudRate;
    input.currentBaudRate = configuredBaudRate;
    input.scanIntervalMs = kScanIntervalMs;
    state.lastScanUs = kBootUs;
  }

  uint32_t pollAt(uint64_t nowUs) {
    input.nowUs = nowUs;
    const uint32_t nextBaudRate = mmpr::nextGpsBaudScanRate(input, state);
    if (nextBaudRate != 0) {
      input.currentBaudRate = nextBaudRate;
    }
    return nextBaudRate;
  }
};

void testCycleFromBareM10Default() {
  SimulatedGpsUart uart(38400);
  check(uart.pollAt(kBootUs + kScanIntervalUs - 1) == 0, "no switch before the first interval elapses");
  // Configured 38400 == candidate 38400, so the cycle visits 9600 then 115200.
  check(uart.pollAt(kBootUs + kScanIntervalUs) == 9600, "first scan step goes to 9600");
  check(uart.pollAt(kBootUs + kScanIntervalUs + 10) == 0, "steps are rate-limited to one per interval");
  check(uart.pollAt(kBootUs + 2 * kScanIntervalUs) == 115200, "second step goes to 115200");
  check(uart.pollAt(kBootUs + 3 * kScanIntervalUs) == 38400, "third step wraps back to the configured rate");
  check(uart.pollAt(kBootUs + 4 * kScanIntervalUs) == 9600, "cycle repeats");
}

void testCycleFromNonCandidateRate() {
  SimulatedGpsUart uart(57600);
  check(uart.pollAt(kBootUs + kScanIntervalUs) == 38400, "57600 config: first step 38400");
  check(uart.pollAt(kBootUs + 2 * kScanIntervalUs) == 9600, "57600 config: then 9600");
  check(uart.pollAt(kBootUs + 3 * kScanIntervalUs) == 115200, "57600 config: then 115200");
  check(uart.pollAt(kBootUs + 4 * kScanIntervalUs) == 57600, "57600 config: back to configured");
}

void testNineSixHundredBoardLocksWithinTwoIntervals() {
  // Owner bench item: a 9600 carrier board on a node configured for 38400.
  SimulatedGpsUart uart(38400);
  uint64_t nowUs = kBootUs;
  uint64_t lockedAtUs = 0;
  for (int step = 0; step < 20 && lockedAtUs == 0; ++step) {
    nowUs += kScanIntervalUs / 2;
    uart.pollAt(nowUs);
    if (uart.input.currentBaudRate == 9600) {
      lockedAtUs = nowUs;
      uart.input.nmeaStreamHealthy = true;  // first valid sentence arrives
    }
  }
  check(lockedAtUs != 0 && lockedAtUs - kBootUs <= 2 * kScanIntervalUs, "9600 board reached within two intervals");
  for (int step = 0; step < 10; ++step) {
    nowUs += kScanIntervalUs;
    check(uart.pollAt(nowUs) == 0, "healthy stream stops scanning");
  }
  check(uart.input.currentBaudRate == 9600, "rate stays at the locked 9600");
}

void testStopConditions() {
  SimulatedGpsUart withFix(38400);
  withFix.input.hasFix = true;
  check(withFix.pollAt(kBootUs + 10 * kScanIntervalUs) == 0, "held fix suppresses scanning");

  SimulatedGpsUart disabled(38400);
  disabled.input.scanIntervalMs = 0;
  check(disabled.pollAt(kBootUs + 10 * kScanIntervalUs) == 0, "interval 0 disables scanning");

  // Stream goes missing after a lock: scanning resumes from where the cycle was.
  SimulatedGpsUart lostStream(38400);
  lostStream.input.nmeaStreamHealthy = true;
  check(lostStream.pollAt(kBootUs + 5 * kScanIntervalUs) == 0, "healthy: no scan");
  lostStream.input.nmeaStreamHealthy = false;
  check(lostStream.pollAt(kBootUs + 6 * kScanIntervalUs) == 9600, "stream lost: scanning resumes");
}

void testUnstampedClockScansImmediately() {
  mmpr::GpsBaudScanState state;  // lastScanUs == 0
  mmpr::GpsBaudScanInput input;
  input.configuredBaudRate = 9600;
  input.currentBaudRate = 9600;
  input.scanIntervalMs = kScanIntervalMs;
  input.nowUs = 5;
  check(mmpr::nextGpsBaudScanRate(input, state) == 38400, "unstamped scan clock steps at once");
  check(state.lastScanUs == 5, "scan step stamps the clock");
}

}  // namespace

int main() {
  testCycleFromBareM10Default();
  testCycleFromNonCandidateRate();
  testNineSixHundredBoardLocksWithinTwoIntervals();
  testStopConditions();
  testUnstampedClockScansImmediately();
  if (failures == 0) {
    std::printf("gps_baud_scan_schedule: all checks passed\n");
  }
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
