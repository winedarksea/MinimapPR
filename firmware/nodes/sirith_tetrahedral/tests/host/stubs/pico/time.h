#pragma once

// Host stand-in for pico-sdk's pico/time.h so NodeRunner/NodeClock compile in
// host tests. Time is a fake monotonic counter the test advances; sleeping
// advances it instead of blocking.

#include <cstdint>

using absolute_time_t = uint64_t;

inline uint64_t& hostFakeMonotonicUs() {
  static uint64_t nowUs = 1000000;
  return nowUs;
}

inline uint64_t time_us_64() { return hostFakeMonotonicUs(); }
inline absolute_time_t get_absolute_time() { return hostFakeMonotonicUs(); }
inline uint32_t to_ms_since_boot(absolute_time_t t) { return static_cast<uint32_t>(t / 1000u); }
inline void sleep_ms(uint32_t ms) { hostFakeMonotonicUs() += static_cast<uint64_t>(ms) * 1000u; }
inline void sleep_us(uint64_t us) { hostFakeMonotonicUs() += us; }
inline absolute_time_t make_timeout_time_ms(uint32_t ms) {
  return hostFakeMonotonicUs() + (static_cast<uint64_t>(ms) * 1000u);
}
inline bool time_reached(absolute_time_t t) { return hostFakeMonotonicUs() >= t; }
