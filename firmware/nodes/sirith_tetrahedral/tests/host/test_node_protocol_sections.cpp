// Host test + generator for the shared MMB3 frame-section parity fixture
// (tests/fixtures/mmb3_frame_section_parity_cases.json at the repo root).
//
// The fixture's bytes come FROM this firmware encoder, so the server decoders
// (Rust core/sidecar, Python direct ingest) are tested against exactly what the
// nodes emit:
//   test_node_protocol_sections                 re-encode every case, compare to the fixture
//   test_node_protocol_sections --write <path>  regenerate the fixture
//
// Sections covered: 0x0040 audio_sample_format (PcmSample.h) and 0x0080
// position_fix (WirePositionFix.h). The legacy case is also pinned to bytes
// captured from the pre-section encoder (BASE 77d5630) so "no sections" stays
// byte-identical to what deployed servers already parse. A minimal walker
// re-parses every payload (section lengths, frame-0-only position fix, audio
// byte count) as a self-check of the framing.

#include "mmb3_section_fixture_cases.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef MMPR_SECTION_PARITY_FIXTURE
#error "MMPR_SECTION_PARITY_FIXTURE must name the fixture path"
#endif

namespace {

int failures = 0;

void check(bool value, const std::string& label) {
  if (!value) {
    ++failures;
    std::printf("FAIL %s\n", label.c_str());
  }
}

// Case "legacy_pcm16_no_sections" as serialized by NodeProtocol.cpp at BASE
// 77d5630 (before sections 0x0040/0x0080 existed).
const char* const kLegacyCaseHexFromBaseEncoder =
#include "mmb3_legacy_case_base_encoder_hex.inc"
    ;

// --- minimal MMB3 walker ---------------------------------------------------

struct Cursor {
  const std::vector<uint8_t>& bytes;
  size_t at = 0;
  bool ok = true;
  const uint8_t* take(size_t count) {
    if (!ok || at + count > bytes.size()) {
      ok = false;
      return nullptr;
    }
    const uint8_t* p = bytes.data() + at;
    at += count;
    return p;
  }
  uint64_t le(size_t count) {
    const uint8_t* p = take(count);
    uint64_t value = 0;
    for (size_t i = 0; p != nullptr && i < count; ++i) {
      value |= static_cast<uint64_t>(p[i]) << (8u * i);
    }
    return value;
  }
  void skipString() { take(static_cast<size_t>(le(1))); }
};

struct WalkedFrame {
  uint16_t sectionFlags = 0;
  std::vector<uint8_t> audioFormatSection;
  std::vector<uint8_t> positionFixSection;
  size_t audioBytes = 0;
};

bool walkPayload(const std::vector<uint8_t>& payload, std::vector<WalkedFrame>& frames) {
  Cursor c{payload};
  const uint8_t* magic = c.take(4);
  if (magic == nullptr || std::memcmp(magic, "MMB3", 4) != 0 || c.le(1) != 3) {
    return false;
  }
  c.le(1);  // sort_by_toa
  const size_t frameCount = static_cast<size_t>(c.le(2));
  c.skipString();  // node id
  c.le(1);         // node type
  if (c.le(1) != 0) {
    c.take(12);  // legacy f32 geo point
  }
  c.take(static_cast<size_t>(c.le(1)) * 12u);
  const size_t capabilityCount = static_cast<size_t>(c.le(1));
  for (size_t i = 0; i < capabilityCount; ++i) {
    c.skipString();
  }
  for (int i = 0; i < 4; ++i) {
    c.skipString();
  }
  c.le(4);  // boot count
  frames.assign(frameCount, WalkedFrame{});
  for (WalkedFrame& frame : frames) {
    // Fixed header: 4 x u64 times/indices, u32 rate, u8 channels, u8 source,
    // 3 x u64 sequence/toa/tor, u8 time quality, u32 samples_per_channel.
    c.take(32);
    c.le(4);
    const size_t channels = static_cast<size_t>(c.le(1));
    c.take(26);
    const size_t samplesPerChannel = static_cast<size_t>(c.le(4));
    frame.sectionFlags = static_cast<uint16_t>(c.le(2));
    size_t bytesPerSample = 2;
    for (unsigned bit = 0; bit < 16; ++bit) {
      const uint16_t sectionBit = static_cast<uint16_t>(1u << bit);
      if ((frame.sectionFlags & sectionBit) == 0) {
        continue;
      }
      const size_t length = static_cast<size_t>(c.le(2));
      const uint8_t* body = c.take(length);
      if (body == nullptr) {
        return false;
      }
      if (sectionBit == 0x0040u) {
        frame.audioFormatSection.assign(body, body + length);
        bytesPerSample = body[0] / 8u;
      } else if (sectionBit == 0x0080u) {
        frame.positionFixSection.assign(body, body + length);
      }
    }
    frame.audioBytes = samplesPerChannel * channels * bytesPerSample;
    c.take(frame.audioBytes);
  }
  return c.ok && c.at == payload.size();
}

// --- fixture I/O -----------------------------------------------------------

std::string readFile(const char* path) {
  std::ifstream in(path, std::ios::binary);
  std::stringstream buffer;
  buffer << in.rdbuf();
  return buffer.str();
}

// The fixture is written by writeFixtureJson(); every case has
// `"name": "<name>"` followed later by `"payload_hex": "<hex>"`.
std::string fixtureHexForCase(const std::string& fixture, const std::string& name) {
  const size_t nameAt = fixture.find("\"name\": \"" + name + "\"");
  if (nameAt == std::string::npos) {
    return {};
  }
  const std::string key = "\"payload_hex\": \"";
  const size_t keyAt = fixture.find(key, nameAt);
  if (keyAt == std::string::npos) {
    return {};
  }
  const size_t start = keyAt + key.size();
  const size_t end = fixture.find('"', start);
  return end == std::string::npos ? std::string{} : fixture.substr(start, end - start);
}

void checkCaseStructure(const fixture::CaseSpec& spec, const std::vector<uint8_t>& payload) {
  std::vector<WalkedFrame> frames;
  check(walkPayload(payload, frames), spec.name + ": payload walks cleanly");
  check(frames.size() == spec.frames.size(), spec.name + ": frame count");
  for (size_t i = 0; i < frames.size() && i < spec.frames.size(); ++i) {
    const fixture::FrameSpec& frameSpec = spec.frames[i];
    const std::string where = spec.name + " frame " + std::to_string(i);
    const bool expectFormat = !frameSpec.format.isLegacy();
    const bool expectFix = i == 0 && frameSpec.hasPositionFix;
    check(frames[i].sectionFlags == fixture::expectedSectionFlags(frameSpec, i), where + ": section flags");
    check(((frames[i].sectionFlags & 0x0040u) != 0) == expectFormat, where + ": 0x0040 presence");
    check(((frames[i].sectionFlags & 0x0080u) != 0) == expectFix, where + ": 0x0080 presence");
    if (expectFormat) {
      check(frames[i].audioFormatSection ==
                std::vector<uint8_t>{frameSpec.format.bitsPerSample, frameSpec.format.gainShiftBits,
                                     frameSpec.format.flags, 0},
            where + ": 0x0040 bytes");
    }
    if (expectFix) {
      check(frames[i].positionFixSection.size() == mmpr::kPositionFixSectionBytes, where + ": 0x0080 length");
    }
    check(frames[i].audioBytes == frameSpec.sampleInts.size() * frameSpec.format.bytesPerSample(),
          where + ": audio byte count");
  }
}

int writeFixture(const char* path) {
  std::string json;
  if (!fixture::buildFixtureJson(json)) {
    std::printf("fixture encode failed\n");
    return EXIT_FAILURE;
  }
  std::ofstream out(path, std::ios::binary);
  out << json;
  std::printf("wrote %s (%zu bytes)\n", path, json.size());
  return out.good() ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::strcmp(argv[1], "--write") == 0) {
    return writeFixture(argv[2]);
  }

  const std::string fixtureText = readFile(MMPR_SECTION_PARITY_FIXTURE);
  check(!fixtureText.empty(), "fixture readable at " MMPR_SECTION_PARITY_FIXTURE);
  const std::vector<fixture::CaseSpec> cases = fixture::buildCases();
  for (const fixture::CaseSpec& spec : cases) {
    std::vector<uint8_t> payload;
    check(fixture::encodeCase(spec, payload), spec.name + ": encodes");
    const std::string hex = fixture::toHex(payload);
    check(hex == fixtureHexForCase(fixtureText, spec.name), spec.name + ": bytes equal fixture");
    checkCaseStructure(spec, payload);
    if (spec.name == fixture::kLegacyCaseName) {
      check(hex == kLegacyCaseHexFromBaseEncoder, "legacy case byte-identical to BASE encoder");
    }
    // JSON frames cannot carry the 0x0040 format: only legacy pcm16 may use them.
    const std::vector<uint8_t> wireBytes = fixture::wireBytesFor(spec.frames.front());
    const mmpr::AudioFrame frame = fixture::frameFor(spec.frames.front(), 0, wireBytes);
    mmpr::IngestPayloadParts jsonParts;
    check(mmpr::buildFramePayloadParts(frame, nullptr, jsonParts) == frame.audioSampleFormat.isLegacy(),
          spec.name + ": JSON frame encodes only the legacy format");
  }

  // The full fixture text is deterministic: a stale or hand-edited fixture fails.
  std::string regenerated;
  check(fixture::buildFixtureJson(regenerated) && regenerated == fixtureText,
        "fixture equals regenerated JSON (rerun with --write after an intended change)");

  if (failures == 0) {
    std::printf("test_node_protocol_sections: %zu cases, all checks passed\n", cases.size());
  }
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
