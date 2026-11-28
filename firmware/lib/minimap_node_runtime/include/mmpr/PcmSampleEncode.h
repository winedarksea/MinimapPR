#pragma once

// Signed-24-bit capture sample -> wire sample encoders (wire modes 0, 1, 2).
//
// Every capture path first normalises a slot word to a signed 24-bit value
// (PcmSlotDecode.h). This header turns that value into what goes on the wire:
//   mode 0  pcm16 = s24 >> 8                               (legacy truncation)
//   mode 1  pcm16 = sat16(round((s24 << shift + tpdf) / 256))
//   mode 2  pcm24 = sat24(s24 << shift)
// Mode 1 exists because the legacy truncation throws away the 8 bits below the
// pcm16 LSB, which is where a quiet-site noise floor and faint long-range calls
// live. The gain shift moves them above the cut; TPDF dither turns the remaining
// truncation into signal-independent noise instead of level-dependent
// distortion that would otherwise bias faint-call detection and correlation.
//
// Integer-only and branch-light: it runs once per sample in the capture path
// (RP2350 core 0, ESP32-S3 capture task). Pure C++ (<cstdint>).

#include <cstdint>

#include "mmpr/PcmSample.h"

namespace mmpr {

// Bits between the 24-bit capture LSB and the pcm16 LSB.
constexpr uint8_t kSigned24ToPcm16DiscardedBits = 8;
constexpr int64_t kPcm16RoundingOffsetInSigned24Units = 1 << (kSigned24ToPcm16DiscardedBits - 1);
constexpr uint32_t kTpdfDitherDrawMask = (1u << kSigned24ToPcm16DiscardedBits) - 1u;
// Any non-zero seed works for xorshift32; distinct sources pass distinct seeds so
// co-located channels never share a dither sequence (shared dither would add a
// common component, i.e. a spurious zero-lag correlation peak).
constexpr uint32_t kDefaultTpdfDitherSeed = 0x2545F491u;

struct TpdfDitherState {
  uint32_t xorshiftState = kDefaultTpdfDitherSeed;
};

inline uint32_t nextXorshift32(uint32_t& state) {
  // Marsaglia xorshift32 (13, 17, 5): full period 2^32 - 1, three shifts.
  uint32_t x = state == 0 ? kDefaultTpdfDitherSeed : state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  state = x;
  return x;
}

// Triangular dither in signed-24 units: difference of two independent uniform
// draws over one pcm16 LSB (256 units), so the result lies in [-255, 255] with
// mean 0 -- at most +/-1 pcm16 LSB after rounding. Both draws come from one
// xorshift step (low byte and the byte above it).
inline int32_t drawTpdfDitherInSigned24Units(TpdfDitherState& state) {
  const uint32_t random = nextXorshift32(state.xorshiftState);
  const int32_t firstUniformDraw = static_cast<int32_t>(random & kTpdfDitherDrawMask);
  const int32_t secondUniformDraw =
      static_cast<int32_t>((random >> kSigned24ToPcm16DiscardedBits) & kTpdfDitherDrawMask);
  return firstUniformDraw - secondUniformDraw;
}

inline int32_t saturateToPcm16Range(int64_t value) {
  return value > INT16_MAX ? INT16_MAX : (value < INT16_MIN ? INT16_MIN : static_cast<int32_t>(value));
}

inline int32_t saturateToSigned24Range(int64_t value) {
  return value > kSigned24Max ? kSigned24Max
                              : (value < kSigned24Min ? kSigned24Min : static_cast<int32_t>(value));
}

// Legacy pcm16: arithmetic shift (floor), bit-exact with the pre-format decoder.
inline int16_t encodeSigned24ToPcm16Truncated(int32_t signed24) {
  return static_cast<int16_t>(saturateToPcm16Range(signed24 >> kSigned24ToPcm16DiscardedBits));
}

// pcm16 per `format` (gain shift, optional TPDF dither). Without dither this is
// floor truncation of the shifted value, so a legacy format reproduces mode 0
// exactly. With dither it rounds to nearest: TPDF + floor would leave a -0.5 LSB
// DC offset.
inline int16_t encodeSigned24ToWirePcm16(
    int32_t signed24,
    const WireAudioSampleFormat& format,
    TpdfDitherState& ditherState) {
  // int64: s24 << 8 plus dither and rounding can pass INT32_MAX at full scale.
  const int64_t shifted = static_cast<int64_t>(signed24) * (int64_t{1} << format.gainShiftBits);
  if (!format.tpdfDither()) {
    return static_cast<int16_t>(saturateToPcm16Range(shifted >> kSigned24ToPcm16DiscardedBits));
  }
  const int64_t dithered =
      shifted + drawTpdfDitherInSigned24Units(ditherState) + kPcm16RoundingOffsetInSigned24Units;
  return static_cast<int16_t>(saturateToPcm16Range(dithered >> kSigned24ToPcm16DiscardedBits));
}

// pcm24 per `format`: gain shift with saturation, no truncation, no dither.
inline int32_t encodeSigned24ToWireSigned24(int32_t signed24, const WireAudioSampleFormat& format) {
  return saturateToSigned24Range(static_cast<int64_t>(signed24) * (int64_t{1} << format.gainShiftBits));
}

// Exact widening of a pcm16-native source (synthetic, silence, PDM decimator) to
// the 24-bit wire scale: same level, 8 zero LSBs.
inline int32_t widenPcm16ToSigned24(int16_t pcm16) {
  return static_cast<int32_t>(pcm16) * (1 << kSigned24ToPcm16DiscardedBits);
}

}  // namespace mmpr
