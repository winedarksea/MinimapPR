#pragma once

// Cases + JSON writer for tests/fixtures/mmb3_frame_section_parity_cases.json.
// Every payload is produced by the real firmware serializer
// (buildBinaryStoreForwardPayloadParts); the expected decoded values are
// derived from the encoder inputs, so server decoders must reproduce them.

#include "mmpr/NodeProtocol.h"
#include "mmpr/PcmSample.h"
#include "mmpr/WirePositionFix.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace fixture {

constexpr const char* kLegacyCaseName = "legacy_pcm16_no_sections";
constexpr uint8_t kChannels = 2;
constexpr size_t kSamplesPerChannel = 4;

struct FrameSpec {
  mmpr::WireAudioSampleFormat format = mmpr::kLegacyWireAudioSampleFormat;
  std::vector<int32_t> sampleInts;  // interleaved wire integers (pcm16 or signed-24 range)
  bool hasPositionFix = false;      // set on the AudioFrame; only frame 0 serializes it
  mmpr::WirePositionFix positionFix = {};
  bool withDiagnostics = false;  // timing + environment + holdover sections too
};

struct CaseSpec {
  std::string name;
  std::string description;
  std::vector<FrameSpec> frames;
};

inline const mmpr::NodeDescriptor& fixtureDescriptor() {
  static const mmpr::Vec3 offsets[kChannels] = {{0.05f, 0.0f, 0.0f}, {-0.05f, 0.0f, 0.0f}};
  static const char* const capabilities[] = {"audio"};
  static const mmpr::NodeDescriptor descriptor = {
      "fixture-node", mmpr::NodeType::kSirithTetra, true, mmpr::makeGeoPoint(47.6205f, -122.3493f, 56.0f),
      offsets, kChannels, capabilities, 1, "host-fixture", "fixture-fw", "locked", "gps", 7};
  return descriptor;
}

inline const mmpr::EnvironmentalSample& fixtureEnvironment() {
  static const mmpr::EnvironmentalSample environment = {true, 21.5f, true, 0.5f, "sht45"};
  return environment;
}

inline std::vector<uint8_t> wireBytesFor(const FrameSpec& spec) {
  std::vector<uint8_t> bytes;
  if (spec.format.bitsPerSample == 24) {
    mmpr::appendInterleavedSigned24AsPcm24le(bytes, spec.sampleInts.data(), spec.sampleInts.size());
  } else {
    const std::vector<int16_t> pcm16(spec.sampleInts.begin(), spec.sampleInts.end());
    mmpr::appendInterleavedPcm16AsWireBytes(bytes, pcm16.data(), pcm16.size());
  }
  return bytes;
}

inline mmpr::AudioFrame frameFor(const FrameSpec& spec, size_t index, const std::vector<uint8_t>& wireBytes) {
  mmpr::AudioFrame frame = {};
  const uint64_t startSample = 96000u + (index * kSamplesPerChannel);
  frame.startTimeNs = 1764288000000000000ULL + (index * 83333ULL);
  frame.endTimeNs = frame.startTimeNs + 83333ULL;
  frame.startSampleIndex = startSample;
  frame.endSampleIndex = startSample + kSamplesPerChannel;
  frame.sampleRateHz = 48000;
  frame.channels = kChannels;
  frame.audioSourceType = mmpr::AudioSourceType::kTdm;
  frame.sequence = 500u + index;
  frame.toaNs = frame.startTimeNs;
  frame.torNs = frame.startTimeNs + 2000000ULL;
  frame.timeQuality = mmpr::TimeQuality::kGpsLocked;
  frame.interleavedSamples = reinterpret_cast<const int16_t*>(wireBytes.data());
  frame.samplesPerChannel = kSamplesPerChannel;
  frame.ringFramesCapacity = 32;
  frame.queueSlotsCapacity = 40;
  frame.wifiRssiDbm = -61;
  frame.bootId = 0x12345678u;
  if (spec.withDiagnostics) {
    frame.hasTimingDiagnostics = true;
    frame.timingHasGpsAnchor = true;
    frame.ppsEdgeCount = 42;
    frame.ppsPhaseErrorNs = -125;
    frame.estimatedPpm = 1.5;
    frame.hasClockHoldoverDiagnostics = true;
    frame.ltValid = true;
    frame.ltPpm = 0.25f;
  }
  frame.audioSampleFormat = spec.format;
  frame.hasPositionFixSection = spec.hasPositionFix;
  frame.positionFix = spec.positionFix;
  return frame;
}

// Complete HTTP body: each part's prefix + audio bytes + suffix, in order.
inline bool encodeCase(const CaseSpec& spec, std::vector<uint8_t>& outPayload) {
  std::vector<std::vector<uint8_t>> wire;
  for (const FrameSpec& frameSpec : spec.frames) {
    wire.push_back(wireBytesFor(frameSpec));
  }
  std::vector<mmpr::AudioFrame> frames;
  std::vector<const mmpr::EnvironmentalSample*> environments;
  for (size_t i = 0; i < spec.frames.size(); ++i) {
    frames.push_back(frameFor(spec.frames[i], i, wire[i]));
    environments.push_back(spec.frames[i].withDiagnostics ? &fixtureEnvironment() : nullptr);
  }
  std::vector<mmpr::IngestPayloadParts> parts;
  if (!mmpr::buildBinaryStoreForwardPayloadParts(
          fixtureDescriptor(), frames.data(), environments.data(), frames.size(), true, parts)) {
    return false;
  }
  outPayload.clear();
  for (size_t i = 0; i < parts.size(); ++i) {
    if (parts[i].rawAudioBytes != wire[i].size()) {
      return false;
    }
    outPayload.insert(outPayload.end(), parts[i].prefix.begin(), parts[i].prefix.end());
    outPayload.insert(outPayload.end(), wire[i].begin(), wire[i].end());
    outPayload.insert(outPayload.end(), parts[i].suffix.begin(), parts[i].suffix.end());
  }
  return true;
}

inline std::string toHex(const std::vector<uint8_t>& bytes) {
  static const char* const digits = "0123456789abcdef";
  std::string hex;
  hex.reserve(bytes.size() * 2u);
  for (uint8_t b : bytes) {
    hex.push_back(digits[b >> 4]);
    hex.push_back(digits[b & 0x0fu]);
  }
  return hex;
}

inline std::vector<CaseSpec> buildCases() {
  const std::vector<int32_t> pcm16Ints = {0, 1, -1, 32767, -32768, 1234, -1234, 16384};
  const std::vector<int32_t> pcm16IntsFrame1 = {-2, 2, 100, -100, 8191, -8192, 30000, -30000};
  const std::vector<int32_t> pcm24Ints = {0, 1, -1, 8388607, -8388608, 123456, -123456, 4194304};
  const mmpr::WireAudioSampleFormat mode1Shift4 =
      mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kPcm16GainShiftTpdfDither, 4);
  const mmpr::WireAudioSampleFormat mode1Shift2 =
      mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kPcm16GainShiftTpdfDither, 2);
  const mmpr::WireAudioSampleFormat mode2Shift0 =
      mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kPcm24Packed, 0);
  const mmpr::WireAudioSampleFormat mode2Shift3 =
      mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kPcm24Packed, 3);

  // A GGA/RMC fix as NmeaGpsSource holds it (no GST: horizontal accuracy absent).
  mmpr::GpsPositionFix gpsFix;
  gpsFix.hasFix = true;
  gpsFix.latitudeDeg = 47.620512345678912;
  gpsFix.longitudeDeg = -122.349312345678901;
  gpsFix.hasAltitude = true;
  gpsFix.altitudeMslM = 56.25f;
  gpsFix.hasHorizontalDilution = true;
  gpsFix.horizontalDilutionOfPrecision = 0.875f;
  gpsFix.hasSatellitesUsed = true;
  gpsFix.satellitesUsed = 11;
  gpsFix.hasGgaFixQuality = true;
  gpsFix.ggaFixQuality = 2;
  const mmpr::WirePositionFix tetraFix = mmpr::makeWirePositionFix(&gpsFix, true, 120.5f);

  mmpr::WirePositionFix allFlagsFix = tetraFix;  // h_acc needs GST/UBX: set directly
  allFlagsFix.flags |= mmpr::kPositionFixFlagHasHorizontalAccuracy;
  allFlagsFix.horizontalAccuracyM = 1.75f;

  mmpr::GpsPositionFix noFixGga;
  noFixGga.hasHorizontalDilution = true;
  noFixGga.horizontalDilutionOfPrecision = 25.5f;
  noFixGga.hasSatellitesUsed = true;
  noFixGga.satellitesUsed = 2;
  noFixGga.hasGgaFixQuality = true;
  noFixGga.ggaFixQuality = 0;
  const mmpr::WirePositionFix noFixWire = mmpr::makeWirePositionFix(&noFixGga, false, 0.0f);

  const mmpr::WirePositionFix headingOnly = mmpr::makeWirePositionFix(nullptr, true, 240.0f);

  auto frame = [](mmpr::WireAudioSampleFormat format, std::vector<int32_t> ints) {
    FrameSpec spec;
    spec.format = format;
    spec.sampleInts = std::move(ints);
    return spec;
  };
  auto withFix = [](FrameSpec spec, const mmpr::WirePositionFix& fix) {
    spec.hasPositionFix = true;
    spec.positionFix = fix;
    return spec;
  };
  const mmpr::WireAudioSampleFormat legacy = mmpr::kLegacyWireAudioSampleFormat;

  FrameSpec batchFrame0 = withFix(frame(mode1Shift2, pcm16Ints), tetraFix);
  batchFrame0.withDiagnostics = true;
  const FrameSpec batchFrame1 = withFix(frame(mode1Shift2, pcm16IntsFrame1), tetraFix);

  return {
      {kLegacyCaseName, "Mode 0 legacy pcm16: no 0x0040/0x0080, byte-identical to pre-section firmware.",
       {frame(legacy, pcm16Ints)}},
      {"mode1_pcm16_shift4_dither", "Mode 1: pcm16 after a 4-bit gain shift with TPDF dither (0x0040 only).",
       {frame(mode1Shift4, pcm16Ints)}},
      {"mode2_pcm24_shift0", "Mode 2: packed pcm24le, no shift (0x0040 only; audio is 3 bytes/sample).",
       {frame(mode2Shift0, pcm24Ints)}},
      {"mode2_pcm24_shift3", "Mode 2 with a 3-bit gain shift: decode divides by 2^23 then 2^3.",
       {frame(mode2Shift3, pcm24Ints)}},
      {"position_fix_gps_and_baked_heading",
       "Legacy audio + 0x0080 as a tetra with GPS fix and compass-baked heading emits (no h_acc).",
       {withFix(frame(legacy, pcm16Ints), tetraFix)}},
      {"position_fix_all_flags", "Every 0x0080 flag set, including horizontal accuracy (GST/UBX receivers).",
       {withFix(frame(legacy, pcm16Ints), allFlagsFix)}},
      {"position_fix_no_fix_gga_only",
       "GPS present but no fix: lat/lon/alt absent (unplaced), GGA HDOP/sats/quality present.",
       {withFix(frame(legacy, pcm16Ints), noFixWire)}},
      {"position_fix_heading_only", "No GPS receiver; only the baked heading is reported.",
       {withFix(frame(legacy, pcm16Ints), headingOnly)}},
      {"both_sections_two_frame_batch",
       "Mode 1 shift 2 batch of two frames with diagnostics sections: 0x0040 on both frames, "
       "0x0080 on the first frame only, sections in ascending bit order.",
       {batchFrame0, batchFrame1}},
  };
}

// --- JSON ------------------------------------------------------------------

inline std::string jsonNumber(double value) {
  char buffer[40];
  std::snprintf(buffer, sizeof(buffer), "%.17g", value);
  return buffer;
}

inline std::string jsonOptional(bool present, double value) {
  return present ? jsonNumber(value) : std::string("null");
}

inline std::string positionFixJson(const mmpr::WirePositionFix& fix) {
  using namespace mmpr;
  const uint16_t f = fix.flags;
  const bool hasFix = (f & kPositionFixFlagHasFix) != 0;
  std::string out = "{\"flags\": " + std::to_string(f);
  out += ", \"latitude_deg\": " + jsonOptional(hasFix, fix.latitudeDeg);
  out += ", \"longitude_deg\": " + jsonOptional(hasFix, fix.longitudeDeg);
  out += ", \"altitude_msl_m\": " + jsonOptional((f & kPositionFixFlagHasAltitude) != 0, fix.altitudeMslM);
  out += ", \"hdop\": " + jsonOptional((f & kPositionFixFlagHasHdop) != 0, fix.horizontalDilutionOfPrecision);
  out += ", \"horizontal_accuracy_m\": " +
         jsonOptional((f & kPositionFixFlagHasHorizontalAccuracy) != 0, fix.horizontalAccuracyM);
  out += ", \"satellites_used\": " +
         jsonOptional((f & kPositionFixFlagHasSatellitesUsed) != 0, fix.satellitesUsed);
  out += ", \"gga_fix_quality\": " +
         jsonOptional((f & kPositionFixFlagHasGgaFixQuality) != 0, fix.ggaFixQuality);
  out += ", \"baked_heading_deg\": " +
         jsonOptional((f & kPositionFixFlagHasBakedHeading) != 0, fix.bakedHeadingDeg);
  return out + "}";
}

// Independent of the serializer: what the frame's u16 section-flags word must be.
inline uint16_t expectedSectionFlags(const FrameSpec& spec, size_t index) {
  uint16_t flags = 0x0004u;                        // transport health: always emitted
  flags |= spec.withDiagnostics ? 0x0013u : 0u;    // timing 0x01, environment 0x02, holdover 0x10
  flags |= spec.format.isLegacy() ? 0u : 0x0040u;  // audio_sample_format
  flags |= (index == 0 && spec.hasPositionFix) ? 0x0080u : 0u;
  return flags;
}

inline std::string frameJson(const FrameSpec& spec, size_t index) {
  const mmpr::WireAudioSampleFormat& format = spec.format;
  const uint16_t sectionFlags = expectedSectionFlags(spec, index);
  const bool fixEmitted = (sectionFlags & 0x0080u) != 0;
  std::string out = "        {\n";
  out += "          \"sequence\": " + std::to_string(500u + index) + ",\n";
  out += "          \"channels\": " + std::to_string(kChannels) + ",\n";
  out += "          \"samples_per_channel\": " + std::to_string(kSamplesPerChannel) + ",\n";
  out += "          \"section_flags\": " + std::to_string(sectionFlags) + ",\n";
  out += "          \"audio_sample_format\": ";
  out += format.isLegacy() ? std::string("null")
                           : "{\"bits_per_sample\": " + std::to_string(format.bitsPerSample) +
                                 ", \"gain_shift_bits\": " + std::to_string(format.gainShiftBits) +
                                 ", \"flags\": " + std::to_string(format.flags) +
                                 ", \"tpdf_dither\": " + (format.tpdfDither() ? "true" : "false") + "}";
  out += ",\n          \"position_fix\": ";
  out += fixEmitted ? positionFixJson(spec.positionFix) : std::string("null");
  out += ",\n          \"sample_ints\": [";
  const double scale = std::ldexp(1.0, format.bitsPerSample - 1 + format.gainShiftBits);
  std::string samples;
  for (size_t i = 0; i < spec.sampleInts.size(); ++i) {
    out += (i == 0 ? "" : ", ") + std::to_string(spec.sampleInts[i]);
    samples += (i == 0 ? "" : ", ") + jsonNumber(static_cast<double>(spec.sampleInts[i]) / scale);
  }
  out += "],\n          \"expected_samples\": [" + samples + "]\n";
  return out + "        }";
}

inline bool buildFixtureJson(std::string& out) {
  out = "{\n";
  out += "  \"schema\": \"mmb3_frame_section_parity_cases/v1\",\n";
  out += "  \"generated_by\": \"firmware/nodes/sirith_tetrahedral/tests/host/test_node_protocol_sections.cpp "
         "--write (do not hand-edit)\",\n";
  out += "  \"decode_rule\": \"sample = int / 2^(bits_per_sample-1) / 2^gain_shift_bits; "
         "no 0x0040 section = pcm16, shift 0, no dither\",\n";
  out += "  \"section_0x0040_audio_sample_format\": \"4 bytes: u8 bits_per_sample (16|24), u8 gain_shift_bits, "
         "u8 flags (bit0 TPDF dither), u8 reserved=0\",\n";
  out += "  \"section_0x0080_position_fix\": \"36 bytes LE: u16 flags, f64 latitude_deg, f64 longitude_deg, "
         "f32 altitude_msl_m, f32 hdop, f32 horizontal_accuracy_m, u8 satellites_used, u8 gga_fix_quality, "
         "f32 baked_heading_deg; flags 0x01 fix(lat/lon) 0x02 altitude 0x04 hdop 0x08 horizontal_accuracy "
         "0x10 satellites_used 0x20 gga_fix_quality 0x40 baked_heading; fields with a clear flag are 0 "
         "and decode to null; first frame of a batch only\",\n";
  out += "  \"cases\": [\n";
  const std::vector<CaseSpec> cases = buildCases();
  for (size_t c = 0; c < cases.size(); ++c) {
    std::vector<uint8_t> payload;
    if (!encodeCase(cases[c], payload)) {
      return false;
    }
    out += "    {\n";
    out += "      \"name\": \"" + cases[c].name + "\",\n";
    out += "      \"description\": \"" + cases[c].description + "\",\n";
    out += "      \"payload_hex\": \"" + toHex(payload) + "\",\n";
    out += "      \"frames\": [\n";
    for (size_t f = 0; f < cases[c].frames.size(); ++f) {
      out += frameJson(cases[c].frames[f], f) + (f + 1 < cases[c].frames.size() ? ",\n" : "\n");
    }
    out += "      ]\n";
    out += c + 1 < cases.size() ? "    },\n" : "    }\n";
  }
  out += "  ]\n}\n";
  return true;
}

}  // namespace fixture
