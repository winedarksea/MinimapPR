#pragma once

// Left-justified serial-audio slot -> signed-24 / wire PCM decode.
//
// This is the single definition of how a raw captured audio word becomes the
// sample that goes on the wire (pcm16 or pcm24, see PcmSample.h). It was extracted from
// SirithPicoTdmSource.cpp / PicoI2SMonoSource.cpp (which each carried an
// identical private copy) so that the RP2350 PIO capture path and the ESP32-S3
// I2S/TDM capture path cannot drift apart: the ESP node's whole value is being
// bit-comparable with the Pico node on the same acoustic input, and that only
// holds if both run this exact arithmetic.
//
// Pure C++ (<cstdint> + mmpr headers) — no pico-sdk, no ESP-IDF.
//
// Capture geometry it assumes: `validBits` of MSB-first PCM sitting at the top
// of a `slotBits`-wide word, i.e. left-justified, with the low
// (slotBits - validBits) bits being pad the source does not drive.
// `captureBitOffset` corrects for a capture path whose sampling point is off by
// a whole bit relative to that (the RP2350 PIO needs +1 for the ADAU7112's
// 1-BCLK I2S-style delay; the ESP32-S3 I2S peripheral absorbs the same delay in
// hardware via `bit_shift`, so it needs 0).

#include <cstdint>

#include "mmpr/PcmSampleEncode.h"

namespace mmpr {

// Shifts a captured word so its PCM payload lands left-justified. A positive
// offset shifts left; a negative offset shifts right while preserving the sign
// bit (the payload is already signed and left-justified at that point).
inline uint32_t applyCaptureBitOffset(uint32_t rawWord, int8_t captureBitOffset) {
  if (captureBitOffset > 0) {
    return rawWord << static_cast<uint8_t>(captureBitOffset);
  }
  if (captureBitOffset < 0) {
    // Right-shifting a left-justified PCM word must preserve the sign bit.
    return static_cast<uint32_t>(
        static_cast<int32_t>(rawWord) >> static_cast<uint8_t>(-captureBitOffset));
  }
  return rawWord;
}

// Raw slot word -> signed value at 24-bit full scale (int24 in an int32), the
// common input of every wire encoder (PcmSampleEncode.h). validBits < 24 is
// scaled up exactly; validBits > 24 drops the bits below the 24-bit LSB.
inline int32_t decodeLeftJustifiedSlotToSigned24(
    uint32_t rawWord,
    uint8_t slotBits,
    uint8_t validBits,
    int8_t captureBitOffset) {
  rawWord = applyCaptureBitOffset(rawWord, captureBitOffset);
  const uint8_t paddingBits = static_cast<uint8_t>(slotBits - validBits);
  // ADAU7112 drives 24 valid PCM bits within each 32-bit TDM slot, then SDATA
  // is no longer valid for the remaining clocks. Clamp the pad region low so
  // decode does not depend on bus float or external bias between active slots.
  const uint32_t maskedWord =
      paddingBits == 0 ? rawWord : (rawWord & (~((1u << paddingBits) - 1u)));
  const int32_t signedPayload = static_cast<int32_t>(maskedWord) >> paddingBits;

  constexpr int kSigned24Bits = 24;
  const int shiftToSigned24 = static_cast<int>(validBits) - kSigned24Bits;
  // Multiply rather than left-shift: left-shifting a negative int is UB pre-C++20.
  return shiftToSigned24 > 0 ? (signedPayload >> shiftToSigned24)
                             : (signedPayload * (int32_t{1} << (-shiftToSigned24)));
}

// Legacy pcm16 (wire mode 0): the top 16 bits of the payload, truncated. Kept
// bit-exact with the pre-wire-format decoder; also used by the word diagnostics
// and the ESP loopback self-test, which compare against this exact arithmetic.
inline int16_t decodeLeftJustifiedSlotToPcm16(
    uint32_t rawWord,
    uint8_t slotBits,
    uint8_t validBits,
    int8_t captureBitOffset) {
  return encodeSigned24ToPcm16Truncated(
      decodeLeftJustifiedSlotToSigned24(rawWord, slotBits, validBits, captureBitOffset));
}

// pcm16 per the build's wire format (mode 0 or 1). `ditherState` belongs to the
// calling capture path and advances once per sample when dither is on.
inline int16_t decodeLeftJustifiedSlotToWirePcm16(
    uint32_t rawWord,
    uint8_t slotBits,
    uint8_t validBits,
    int8_t captureBitOffset,
    const WireAudioSampleFormat& wireSampleFormat,
    TpdfDitherState& ditherState) {
  return encodeSigned24ToWirePcm16(
      decodeLeftJustifiedSlotToSigned24(rawWord, slotBits, validBits, captureBitOffset),
      wireSampleFormat,
      ditherState);
}

// Signed 24-bit wire value (mode 2): gain-shifted, saturated, untruncated.
inline int32_t decodeLeftJustifiedSlotToWireSigned24(
    uint32_t rawWord,
    uint8_t slotBits,
    uint8_t validBits,
    int8_t captureBitOffset,
    const WireAudioSampleFormat& wireSampleFormat) {
  return encodeSigned24ToWireSigned24(
      decodeLeftJustifiedSlotToSigned24(rawWord, slotBits, validBits, captureBitOffset),
      wireSampleFormat);
}

}  // namespace mmpr
