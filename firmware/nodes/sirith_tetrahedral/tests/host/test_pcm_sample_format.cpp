// Host tests for the wire sample formats (PcmSample.h, PcmSampleEncode.h,
// PcmSlotDecode.h) and the IAudioSource 24-bit read default: legacy bit-exact
// decode, mode-1 shift/dither/saturation, dither statistics, pcm24le packing,
// and the server's int / 2^(bits-1) / 2^shift decode round trip.

#include "mmpr/IAudioSource.h"
#include "mmpr/PcmSample.h"
#include "mmpr/PcmSampleEncode.h"
#include "mmpr/PcmSlotDecode.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int failures = 0;

void check(bool value, const char* label) {
  if (!value) {
    ++failures;
    std::printf("FAIL %s\n", label);
  }
}

// The decoder exactly as it was before wire formats existed (pre-4C
// PcmSlotDecode.h), kept as the legacy oracle.
int16_t referenceLegacyDecodeToPcm16(uint32_t rawWord, uint8_t slotBits, uint8_t validBits, int8_t offset) {
  rawWord = mmpr::applyCaptureBitOffset(rawWord, offset);
  const uint8_t paddingBits = static_cast<uint8_t>(slotBits - validBits);
  const uint32_t maskedWord = paddingBits == 0 ? rawWord : (rawWord & (~((1u << paddingBits) - 1u)));
  int32_t signedPayload = static_cast<int32_t>(maskedWord) >> paddingBits;
  const int shiftToPcm16 = static_cast<int>(validBits) - 16;
  int32_t pcm16 = shiftToPcm16 > 0 ? (signedPayload >> shiftToPcm16) : (signedPayload * (1 << (-shiftToPcm16)));
  if (pcm16 > 32767) {
    pcm16 = 32767;
  } else if (pcm16 < -32768) {
    pcm16 = -32768;
  }
  return static_cast<int16_t>(pcm16);
}

uint32_t testRandomState = 0x12345678u;
uint32_t nextTestRandom() { return mmpr::nextXorshift32(testRandomState); }

int32_t randomSigned24() {
  return static_cast<int32_t>(nextTestRandom() & 0xFFFFFFu) - (1 << 23);
}

void testLegacyDecodeIsBitExact() {
  const uint8_t validBitsCases[] = {12, 16, 20, 24, 28, 32};
  const int8_t offsetCases[] = {-1, 0, 1};
  bool allEqual = true;
  for (uint8_t validBits : validBitsCases) {
    for (int8_t offset : offsetCases) {
      for (int i = 0; i < 20000; ++i) {
        const uint32_t raw = nextTestRandom();
        if (mmpr::decodeLeftJustifiedSlotToPcm16(raw, 32, validBits, offset) !=
            referenceLegacyDecodeToPcm16(raw, 32, validBits, offset)) {
          allEqual = false;
        }
      }
    }
  }
  check(allEqual, "legacy pcm16 decode is bit-exact with the pre-wire-format decoder");

  // Legacy format routed through the wire encoder is the same truncation.
  mmpr::TpdfDitherState dither;
  bool legacyEncoderEqual = true;
  for (int i = 0; i < 20000; ++i) {
    const uint32_t raw = nextTestRandom();
    if (mmpr::decodeLeftJustifiedSlotToWirePcm16(raw, 32, 24, 1, mmpr::kLegacyWireAudioSampleFormat, dither) !=
        referenceLegacyDecodeToPcm16(raw, 32, 24, 1)) {
      legacyEncoderEqual = false;
    }
  }
  check(legacyEncoderEqual, "legacy wire format == legacy truncation");
  check(dither.xorshiftState == mmpr::kDefaultTpdfDitherSeed, "legacy format never advances the dither PRNG");
}

void testSigned24Decode() {
  // 24 valid bits left-justified in a 32-bit slot, pad bits driven high (must be masked).
  const int32_t payload = -0x123456;
  const uint32_t raw = (static_cast<uint32_t>(payload) << 8) | 0xFFu;
  check(mmpr::decodeLeftJustifiedSlotToSigned24(raw, 32, 24, 0) == payload, "s24 decode keeps all 24 bits");
  // 16 valid bits scale up exactly by 2^8.
  const uint32_t raw16 = static_cast<uint32_t>(static_cast<int32_t>(-1234) * 65536);
  check(mmpr::decodeLeftJustifiedSlotToSigned24(raw16, 32, 16, 0) == -1234 * 256, "s24 decode scales 16-bit");
  check(mmpr::decodeLeftJustifiedSlotToWireSigned24(raw, 32, 24, 0, mmpr::makeWireAudioSampleFormat(
            mmpr::WireSampleMode::kPcm24Packed, 0)) == payload,
        "mode 2 with no shift is lossless");
}

void testGainShiftAndSaturation() {
  const mmpr::WireAudioSampleFormat shiftNoDither = {16, 4, 0};
  mmpr::TpdfDitherState dither;
  check(mmpr::encodeSigned24ToWirePcm16(0x001230, shiftNoDither, dither) == (0x1230 * 16) / 256,
        "shift 4 without dither is floor((s24 << 4) / 256)");
  check(mmpr::encodeSigned24ToWirePcm16(-0x001231, shiftNoDither, dither) ==
            static_cast<int16_t>(std::floor((-0x1231 * 16) / 256.0)),
        "shift 4 without dither floors negatives");

  const mmpr::WireAudioSampleFormat mode1 =
      mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kPcm16GainShiftTpdfDither, 4);
  bool saturatesHigh = true;
  bool saturatesLow = true;
  for (int i = 0; i < 1000; ++i) {
    saturatesHigh &= mmpr::encodeSigned24ToWirePcm16(mmpr::kSigned24Max, mode1, dither) == 32767;
    saturatesLow &= mmpr::encodeSigned24ToWirePcm16(mmpr::kSigned24Min, mode1, dither) == -32768;
  }
  check(saturatesHigh, "mode 1 saturates at +full scale (no wrap)");
  check(saturatesLow, "mode 1 saturates at -full scale (no wrap)");
  // Shift 8 at full scale is the int32 overflow edge for a naive implementation.
  const mmpr::WireAudioSampleFormat maxShift = {16, mmpr::kMaxWireGainShiftBits, mmpr::kAudioSampleFormatFlagTpdfDither};
  check(mmpr::encodeSigned24ToWirePcm16(mmpr::kSigned24Max, maxShift, dither) == 32767, "shift 8 +FS saturates");
  check(mmpr::encodeSigned24ToWirePcm16(mmpr::kSigned24Min, maxShift, dither) == -32768, "shift 8 -FS saturates");

  const mmpr::WireAudioSampleFormat mode2Shift = {24, 2, 0};
  check(mmpr::encodeSigned24ToWireSigned24(0x200000, mode2Shift) == mmpr::kSigned24Max, "pcm24 shift saturates high");
  check(mmpr::encodeSigned24ToWireSigned24(-0x200001, mode2Shift) == mmpr::kSigned24Min, "pcm24 shift saturates low");
  check(mmpr::encodeSigned24ToWireSigned24(-0x1000, mode2Shift) == -0x4000, "pcm24 shift in range is exact");
}

void testDitherStatistics() {
  mmpr::TpdfDitherState dither;
  constexpr int kDraws = 400000;
  double sum = 0.0;
  int minDraw = 0;
  int maxDraw = 0;
  for (int i = 0; i < kDraws; ++i) {
    const int32_t d = mmpr::drawTpdfDitherInSigned24Units(dither);
    sum += d;
    minDraw = d < minDraw ? d : minDraw;
    maxDraw = d > maxDraw ? d : maxDraw;
  }
  check(std::fabs(sum / kDraws) < 1.0, "TPDF dither mean ~0 (in s24 units)");
  check(minDraw >= -255 && maxDraw <= 255, "TPDF dither within one pcm16 LSB");
  check(minDraw < -240 && maxDraw > 240, "TPDF dither spans the full triangle");

  // Per DC input level (various sub-LSB positions, both signs, with shift):
  // output mean is unbiased, error variance ~ 1/4 LSB^2 regardless of level
  // (TPDF makes the first two error moments signal-independent), and every
  // output is within 1 LSB of the undithered rounded value.
  const mmpr::WireAudioSampleFormat mode1 =
      mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kPcm16GainShiftTpdfDither, 2);
  const int32_t levels[] = {0, 16, 32, 48, 5, -5, -32, 100003, -100003, 777777};
  bool unbiased = true;
  bool varianceSignalIndependent = true;
  bool boundedOneLsb = true;
  for (int32_t s24 : levels) {
    const double ideal = (static_cast<double>(s24) * 4.0) / 256.0;
    const int64_t rounded = ((static_cast<int64_t>(s24) * 4) + 128) >> 8;
    constexpr int kSamples = 200000;
    double errorSum = 0.0;
    double errorSquareSum = 0.0;
    for (int i = 0; i < kSamples; ++i) {
      const int16_t out = mmpr::encodeSigned24ToWirePcm16(s24, mode1, dither);
      const double error = out - ideal;
      errorSum += error;
      errorSquareSum += error * error;
      if (out - rounded > 1 || out - rounded < -1) {
        boundedOneLsb = false;
      }
    }
    const double mean = errorSum / kSamples;
    const double variance = errorSquareSum / kSamples - mean * mean;
    if (std::fabs(mean) > 0.01) {
      unbiased = false;
      std::printf("  level %ld mean error %.4f LSB\n", static_cast<long>(s24), mean);
    }
    if (std::fabs(variance - 0.25) > 0.03) {
      varianceSignalIndependent = false;
      std::printf("  level %ld error variance %.4f LSB^2\n", static_cast<long>(s24), variance);
    }
  }
  check(unbiased, "dithered pcm16 is unbiased at every DC level (|mean err| < 0.01 LSB)");
  check(varianceSignalIndependent, "dithered error variance ~0.25 LSB^2 at every level");
  check(boundedOneLsb, "dithered output within +/-1 LSB of the rounded value");

  // Sub-LSB signal survives: a 0.25-LSB DC offset is lost by truncation but
  // recovered on average with dither.
  mmpr::TpdfDitherState dither2;
  const mmpr::WireAudioSampleFormat ditherNoShift = {16, 0, mmpr::kAudioSampleFormatFlagTpdfDither};
  double quarterLsbSum = 0.0;
  for (int i = 0; i < 200000; ++i) {
    quarterLsbSum += mmpr::encodeSigned24ToWirePcm16(64, ditherNoShift, dither2);
  }
  check(mmpr::encodeSigned24ToPcm16Truncated(64) == 0, "truncation erases a 0.25 LSB level");
  check(std::fabs(quarterLsbSum / 200000.0 - 0.25) < 0.01, "dither preserves a 0.25 LSB level on average");
}

void testPcm24lePacking() {
  uint8_t bytes[3] = {};
  mmpr::packSigned24ToPcm24le(0x123456, bytes);
  check(bytes[0] == 0x56 && bytes[1] == 0x34 && bytes[2] == 0x12, "pcm24le is little-endian");
  mmpr::packSigned24ToPcm24le(-1, bytes);
  check(bytes[0] == 0xFF && bytes[1] == 0xFF && bytes[2] == 0xFF, "pcm24le -1");
  mmpr::packSigned24ToPcm24le(mmpr::kSigned24Min, bytes);
  check(bytes[0] == 0x00 && bytes[1] == 0x00 && bytes[2] == 0x80, "pcm24le min");

  const int32_t edges[] = {0, 1, -1, mmpr::kSigned24Max, mmpr::kSigned24Min, 0x123456, -0x123456};
  bool edgesRoundTrip = true;
  for (int32_t value : edges) {
    mmpr::packSigned24ToPcm24le(value, bytes);
    edgesRoundTrip &= mmpr::unpackPcm24leToSigned24(bytes) == value;
  }
  check(edgesRoundTrip, "pcm24le edge values round trip");

  std::vector<int32_t> samples(4096);
  for (int32_t& sample : samples) {
    sample = randomSigned24();
  }
  std::vector<uint8_t> wire = {0xAA};  // appends must not disturb existing bytes
  mmpr::appendInterleavedSigned24AsPcm24le(wire, samples.data(), samples.size());
  bool randomRoundTrip = wire.size() == 1 + (samples.size() * 3) && wire[0] == 0xAA;
  for (size_t i = 0; randomRoundTrip && i < samples.size(); ++i) {
    randomRoundTrip = mmpr::unpackPcm24leToSigned24(wire.data() + 1 + (i * 3)) == samples[i];
  }
  check(randomRoundTrip, "interleaved pcm24le append round trip");

  const int16_t pcm16[] = {0x1234, -2, 32767, -32768};
  std::vector<uint8_t> wire16;
  mmpr::appendInterleavedPcm16AsWireBytes(wire16, pcm16, 4);
  check(wire16.size() == 8 && wire16[0] == 0x34 && wire16[1] == 0x12 && wire16[2] == 0xFE && wire16[3] == 0xFF &&
            wire16[6] == 0x00 && wire16[7] == 0x80,
        "pcm16 wire bytes are little-endian");
}

// Server decode (plan wire contract): value / 2^(bits-1) / 2^shift.
double serverDecodeToFullScale(int32_t wireValue, const mmpr::WireAudioSampleFormat& format) {
  return static_cast<double>(wireValue) / std::ldexp(1.0, format.bitsPerSample - 1) /
         std::ldexp(1.0, format.gainShiftBits);
}

void testServerDecodeRoundTrip() {
  const mmpr::WireAudioSampleFormat modes[] = {
      mmpr::kLegacyWireAudioSampleFormat,
      mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kPcm16GainShiftTpdfDither, 4),
      mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kPcm24Packed, 0),
      mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kPcm24Packed, 3),
  };
  mmpr::TpdfDitherState dither;
  for (const mmpr::WireAudioSampleFormat& format : modes) {
    // Levels that do not clip after the shift: |s24| < 2^23 / 2^shift.
    const int32_t headroom = (1 << 23) >> format.gainShiftBits;
    double worstError = 0.0;
    for (int i = 0; i < 50000; ++i) {
      const int32_t s24 = static_cast<int32_t>(nextTestRandom() % static_cast<uint32_t>(2 * headroom - 1)) -
                          (headroom - 1);
      const double trueLevel = static_cast<double>(s24) / std::ldexp(1.0, 23);
      const int32_t wireValue = format.bitsPerSample == 24
          ? mmpr::encodeSigned24ToWireSigned24(s24, format)
          : mmpr::encodeSigned24ToWirePcm16(s24, format, dither);
      const double error = std::fabs(serverDecodeToFullScale(wireValue, format) - trueLevel);
      worstError = error > worstError ? error : worstError;
    }
    // One wire LSB in full-scale units, referred back through the shift. The
    // legacy floor truncation and the dithered round-to-nearest (+/-1 LSB dither)
    // both stay under 1.5 LSB.
    const double wireLsb = 1.0 / std::ldexp(1.0, format.bitsPerSample - 1) / std::ldexp(1.0, format.gainShiftBits);
    const double allowed = format.bitsPerSample == 24 ? 1e-12 : 1.5 * wireLsb;
    if (worstError > allowed) {
      std::printf("  bits=%u shift=%u worst error %.3g (allowed %.3g)\n",
                  static_cast<unsigned>(format.bitsPerSample),
                  static_cast<unsigned>(format.gainShiftBits),
                  worstError,
                  allowed);
      check(false, "server decode recovers the capture level");
    }
  }
}

void testFormatValidationAndSection() {
  check(mmpr::isValidWireAudioSampleFormat(mmpr::kLegacyWireAudioSampleFormat), "legacy valid");
  check(!mmpr::isValidWireAudioSampleFormat({24, 0, mmpr::kAudioSampleFormatFlagTpdfDither}), "pcm24+dither invalid");
  check(!mmpr::isValidWireAudioSampleFormat({16, 9, 1}), "shift > 8 invalid");
  check(!mmpr::isValidWireAudioSampleFormat({20, 0, 0}), "20-bit invalid");
  check(!mmpr::isValidWireAudioSampleFormat({16, 0, 0x02}), "unknown flag invalid");
  check(mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kLegacyPcm16Truncate, 0).isLegacy(), "mode 0 legacy");

  uint8_t section[mmpr::kAudioSampleFormatSectionBytes] = {0xEE, 0xEE, 0xEE, 0xEE};
  mmpr::encodeAudioSampleFormatSection(
      mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kPcm16GainShiftTpdfDither, 4), section);
  check(section[0] == 16 && section[1] == 4 && section[2] == 0x01 && section[3] == 0, "mode 1 section bytes");
  mmpr::encodeAudioSampleFormatSection(mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kPcm24Packed, 0), section);
  check(section[0] == 24 && section[1] == 0 && section[2] == 0 && section[3] == 0, "mode 2 section bytes");
  check(mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kPcm24Packed, 0).bytesPerSample() == 3, "pcm24 3 B");
}

// pcm16-native source exercising IAudioSource's default 24-bit read path.
class FakePcm16Source final : public mmpr::IAudioSource {
 public:
  bool begin() override { return true; }
  uint32_t sampleRateHz() const override { return 32000; }
  uint8_t channels() const override { return 4; }
  size_t frameSamples() const override { return 64; }
  mmpr::AudioSourceType sourceType() const override { return mmpr::AudioSourceType::kSynthetic; }
  uint32_t availableFrames() const override { return 1; }
  bool readFrame(int16_t* out, size_t samplesPerChannel, mmpr::AudioCaptureTimestamp*) override {
    for (size_t i = 0; i < samplesPerChannel * channels(); ++i) {
      out[i] = static_cast<int16_t>((static_cast<int32_t>(i) * 1031) - 30000);
    }
    return true;
  }
};

void testDefaultReadFrame24Widening() {
  FakePcm16Source source;
  std::vector<int32_t> wide(64 * 4, 0x7EADBEEF);
  check(source.readFrame24Nonblocking(wide.data(), 64), "default readFrame24 succeeds");
  bool exact = true;
  for (size_t i = 0; i < wide.size(); ++i) {
    const int16_t expected = static_cast<int16_t>((static_cast<int32_t>(i) * 1031) - 30000);
    exact &= wide[i] == static_cast<int32_t>(expected) * 256;
  }
  check(exact, "default readFrame24 widens pcm16 in place exactly (x256)");
  check(source.supportsWireSampleFormat(mmpr::kLegacyWireAudioSampleFormat), "pcm16 source: legacy ok");
  check(source.supportsWireSampleFormat({24, 0, 0}), "pcm16 source: widened pcm24 ok");
  check(!source.supportsWireSampleFormat(
            mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kPcm16GainShiftTpdfDither, 4)),
        "pcm16 source: mode 1 refused");
  check(!source.supportsWireSampleFormat({24, 2, 0}), "pcm16 source: shifted pcm24 refused");
}

}  // namespace

int main() {
  testLegacyDecodeIsBitExact();
  testSigned24Decode();
  testGainShiftAndSaturation();
  testDitherStatistics();
  testPcm24lePacking();
  testServerDecodeRoundTrip();
  testFormatValidationAndSection();
  testDefaultReadFrame24Widening();
  if (failures == 0) {
    std::printf("test_pcm_sample_format: all checks passed\n");
  }
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
