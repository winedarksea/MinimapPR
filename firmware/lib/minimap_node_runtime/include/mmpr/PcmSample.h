#pragma once

// Wire audio sample format: what the bytes behind an MMB3 frame's audio payload
// mean, plus the pcm24le packing they may use.
//
// Contract (MMB3 frame section 0x0040 `audio_sample_format`, 4 bytes):
//   byte 0  bits_per_sample  16 | 24 (little-endian signed PCM, interleaved)
//   byte 1  gain_shift_bits  left shift applied on the node before encoding
//   byte 2  flags            bit 0 = TPDF dither applied before truncation
//   byte 3  reserved (0)
// The server decodes int / 2^(bits-1) / 2^gain_shift so absolute level gates stay
// calibrated whatever mode the node runs. A frame without the section is the
// legacy format: pcm16, no shift, no dither.
//
// The format is selected per build (node_config.h MMPR_NODECFG_WIRE_SAMPLE_MODE)
// and flows into the runtime through NodeRunner + audio-source config structs, so
// this header carries no build macros. Pure C++ (<cstdint>, <vector>).

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mmpr {

// Build-time wire modes. Values are the MMPR_NODECFG_WIRE_SAMPLE_MODE numbers.
enum class WireSampleMode : uint8_t {
  kLegacyPcm16Truncate = 0,       // today's format: top 16 of the 24 capture bits
  kPcm16GainShiftTpdfDither = 1,  // pcm16 after a left gain shift + TPDF dither
  kPcm24Packed = 2,               // packed pcm24le, no truncation
};

constexpr uint8_t kAudioSampleFormatFlagTpdfDither = 0x01u;
constexpr size_t kAudioSampleFormatSectionBytes = 4;
// A 24-bit capture word holds 8 bits below the pcm16 LSB; shifting further only
// throws away headroom, so larger shifts are rejected as a config error.
constexpr uint8_t kMaxWireGainShiftBits = 8;

struct WireAudioSampleFormat {
  uint8_t bitsPerSample = 16;
  uint8_t gainShiftBits = 0;
  uint8_t flags = 0;

  constexpr bool tpdfDither() const { return (flags & kAudioSampleFormatFlagTpdfDither) != 0; }
  constexpr size_t bytesPerSample() const { return static_cast<size_t>(bitsPerSample / 8u); }
  constexpr bool isLegacy() const { return bitsPerSample == 16 && gainShiftBits == 0 && flags == 0; }
};

constexpr bool operator==(const WireAudioSampleFormat& a, const WireAudioSampleFormat& b) {
  return a.bitsPerSample == b.bitsPerSample && a.gainShiftBits == b.gainShiftBits && a.flags == b.flags;
}
constexpr bool operator!=(const WireAudioSampleFormat& a, const WireAudioSampleFormat& b) {
  return !(a == b);
}

constexpr WireAudioSampleFormat kLegacyWireAudioSampleFormat = {16, 0, 0};

constexpr bool isValidWireAudioSampleFormat(const WireAudioSampleFormat& format) {
  return (format.bitsPerSample == 16 || format.bitsPerSample == 24) &&
         format.gainShiftBits <= kMaxWireGainShiftBits &&
         (format.flags & static_cast<uint8_t>(~kAudioSampleFormatFlagTpdfDither)) == 0 &&
         // Dither only exists to decorrelate a truncation; pcm24 truncates nothing.
         !(format.bitsPerSample == 24 && format.tpdfDither());
}

constexpr WireAudioSampleFormat makeWireAudioSampleFormat(WireSampleMode mode, uint8_t gainShiftBits) {
  return mode == WireSampleMode::kPcm16GainShiftTpdfDither
             ? WireAudioSampleFormat{16, gainShiftBits, kAudioSampleFormatFlagTpdfDither}
             : (mode == WireSampleMode::kPcm24Packed ? WireAudioSampleFormat{24, gainShiftBits, 0}
                                                     : kLegacyWireAudioSampleFormat);
}

// Section 0x0040 payload bytes, in wire order. For the section emitter.
inline void encodeAudioSampleFormatSection(
    const WireAudioSampleFormat& format,
    uint8_t (&outSectionBytes)[kAudioSampleFormatSectionBytes]) {
  outSectionBytes[0] = format.bitsPerSample;
  outSectionBytes[1] = format.gainShiftBits;
  outSectionBytes[2] = format.flags;
  outSectionBytes[3] = 0;
}

// --- pcm24le packing --------------------------------------------------------

constexpr int32_t kSigned24Max = (1 << 23) - 1;
constexpr int32_t kSigned24Min = -(1 << 23);

inline void packSigned24ToPcm24le(int32_t signed24, uint8_t* outThreeBytes) {
  const uint32_t word = static_cast<uint32_t>(signed24);
  outThreeBytes[0] = static_cast<uint8_t>(word & 0xffu);
  outThreeBytes[1] = static_cast<uint8_t>((word >> 8) & 0xffu);
  outThreeBytes[2] = static_cast<uint8_t>((word >> 16) & 0xffu);
}

inline int32_t unpackPcm24leToSigned24(const uint8_t* threeBytes) {
  const uint32_t word = static_cast<uint32_t>(threeBytes[0]) |
                        (static_cast<uint32_t>(threeBytes[1]) << 8) |
                        (static_cast<uint32_t>(threeBytes[2]) << 16);
  // Sign-extend bit 23.
  return static_cast<int32_t>(word ^ 0x800000u) - 0x800000;
}

// Appends interleaved pcm16 samples as little-endian wire bytes. Written byte by
// byte so the payload is LE regardless of host order (the old reinterpret_cast
// of int16_t storage only happened to be LE on the MCUs).
inline void appendInterleavedPcm16AsWireBytes(
    std::vector<uint8_t>& outWireBytes,
    const int16_t* interleavedSamples,
    size_t sampleCount) {
  const size_t firstNewByte = outWireBytes.size();
  outWireBytes.resize(firstNewByte + (sampleCount * 2u));
  uint8_t* out = outWireBytes.data() + firstNewByte;
  for (size_t i = 0; i < sampleCount; ++i) {
    const uint16_t word = static_cast<uint16_t>(interleavedSamples[i]);
    out[(i * 2u) + 0u] = static_cast<uint8_t>(word & 0xffu);
    out[(i * 2u) + 1u] = static_cast<uint8_t>(word >> 8);
  }
}

// Appends interleaved signed 24-bit samples (int32 containers, already within
// [kSigned24Min, kSigned24Max]) as packed pcm24le wire bytes.
inline void appendInterleavedSigned24AsPcm24le(
    std::vector<uint8_t>& outWireBytes,
    const int32_t* interleavedSamples,
    size_t sampleCount) {
  const size_t firstNewByte = outWireBytes.size();
  outWireBytes.resize(firstNewByte + (sampleCount * 3u));
  uint8_t* out = outWireBytes.data() + firstNewByte;
  for (size_t i = 0; i < sampleCount; ++i) {
    packSigned24ToPcm24le(interleavedSamples[i], out + (i * 3u));
  }
}

}  // namespace mmpr
