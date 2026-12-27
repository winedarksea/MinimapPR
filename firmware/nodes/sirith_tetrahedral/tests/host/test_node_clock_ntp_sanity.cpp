// A nonsense NTP reply must not move the node's clock. One that did (2026-12-26,
// NTP second 0x80004000, a date in 1968) put packet times past 63 bits for two
// hours: later good replies were older than it, and GPS was refused while NTP
// counted as fresh.

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "mmpr/BuildTimestamp.h"
#include "mmpr/NodeClock.h"
#include "pico/time.h"

namespace {

constexpr uint64_t kNsPerSecond = 1000000000ULL;
constexpr uint64_t kDayNs = 86400ULL * kNsPerSecond;
constexpr uint64_t kNtpToUnixSeconds = 2208988800ULL;
constexpr uint64_t kGoodUtcNs = mmpr::kBuildEpochNs + (30ULL * kDayNs);
constexpr uint64_t kToleranceNs = 1000000ULL;

void require(bool condition, const char* what) {
  if (!condition) {
    std::printf("FAILED: %s\n", what);
    std::exit(1);
  }
}

bool isNear(uint64_t actualNs, uint64_t expectedNs) {
  return (actualNs > expectedNs ? actualNs - expectedNs : expectedNs - actualNs) <= kToleranceNs;
}

mmpr::NodeClock startedClock() {
  mmpr::NodeClock clock;
  clock.begin(32000, 512, true, "", 0, 0);
  return clock;
}

void requireRefused(uint64_t badUtcNs, const char* what) {
  mmpr::NodeClock clock = startedClock();
  clock.applyNtpObservation(badUtcNs, time_us_64(), 1000);
  require(clock.timeQuality() == mmpr::TimeQuality::kFreeRunning, what);

  clock.applyNtpObservation(kGoodUtcNs, time_us_64(), 1000);
  require(isNear(clock.nowUtcNs(), kGoodUtcNs), "a good reply sets the clock");

  sleep_ms(10000);
  clock.applyNtpObservation(badUtcNs, time_us_64(), 1000);
  const uint64_t expectedNs = kGoodUtcNs + (10ULL * kNsPerSecond);
  require(isNear(clock.nowUtcNs(), expectedNs), what);
  require(clock.timeQuality() == mmpr::TimeQuality::kNtpDisciplined, "the good reply still counts");
}

}  // namespace

int main() {
  // As NtpClient computes it: before 1970, so the subtraction wraps.
  requireRefused((0x80004000ULL - kNtpToUnixSeconds) * kNsPerSecond, "a date before 1970 is refused");
  requireRefused(mmpr::kBuildEpochNs - (400ULL * kDayNs), "a date before the firmware was built is refused");
  requireRefused(mmpr::kBuildEpochNs + (100ULL * 365ULL * kDayNs), "a date a century ahead is refused");

  // The build time is local time, up to 14 hours ahead of UTC.
  mmpr::NodeClock justBuilt = startedClock();
  const uint64_t justBuiltUtcNs = mmpr::kBuildEpochNs - (14ULL * 3600ULL * kNsPerSecond);
  justBuilt.applyNtpObservation(justBuiltUtcNs, time_us_64(), 1000);
  require(isNear(justBuilt.nowUtcNs(), justBuiltUtcNs), "a node flashed right after the build is synchronized");
  std::printf("ok\n");
  return 0;
}
