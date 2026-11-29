// Host test: NodeRunner packs captured audio into wire bytes per the build's
// wire sample format, and refuses formats the source or serializer cannot carry.
//
//   legacy  published bytes are the source's int16 samples, little-endian,
//           exactly as before the wire-format change
//   pcm24   3-byte pcm24le packing, frames labelled with the format
//   mode 1  refused by a pcm16-native source (nothing to shift/dither)
//   fix     setReportedPositionFix() reaches every published frame

#include "mmpr/IUplinkTransport.h"
#include "mmpr/NodeClock.h"
#include "mmpr/NodeRunner.h"
#include "mmpr/PcmSample.h"
#include "pico/time.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

// Linker-script heap bounds read by PlatformTime.h's freeHeapBytes().
extern "C" {
char __end__;
char __HeapLimit;
}

namespace {

int failures = 0;

void check(bool value, const char* label) {
  if (!value) {
    ++failures;
    std::printf("FAIL %s\n", label);
  }
}

constexpr uint8_t kChannels = 4;
constexpr size_t kFrameSamples = 64;
constexpr uint32_t kSampleRateHz = 32000;

int16_t patternSample(uint64_t sampleIndex, uint8_t channel) {
  return static_cast<int16_t>(static_cast<int32_t>((sampleIndex * 977u + channel * 4099u) & 0xFFFFu) - 32768);
}

// pcm16-native source: one new frame per call, contiguous sample indices.
class PatternSource final : public mmpr::IAudioSource {
 public:
  bool begin() override { return true; }
  uint32_t sampleRateHz() const override { return kSampleRateHz; }
  uint8_t channels() const override { return kChannels; }
  size_t frameSamples() const override { return kFrameSamples; }
  mmpr::AudioSourceType sourceType() const override { return mmpr::AudioSourceType::kSynthetic; }
  uint32_t availableFrames() const override { return framesLeft_ > 0 ? 1u : 0u; }
  bool readFrame(int16_t* out, size_t samplesPerChannel, mmpr::AudioCaptureTimestamp* timestamp) override {
    if (framesLeft_ == 0 || samplesPerChannel != kFrameSamples) {
      return false;
    }
    --framesLeft_;
    for (size_t i = 0; i < kFrameSamples; ++i) {
      for (uint8_t c = 0; c < kChannels; ++c) {
        out[(i * kChannels) + c] = patternSample(nextSampleIndex_ + i, c);
      }
    }
    if (timestamp != nullptr) {
      timestamp->startSampleIndex = nextSampleIndex_;
      timestamp->endSampleIndex = nextSampleIndex_ + kFrameSamples;
      timestamp->blockEndMonotonicUs = time_us_64();
      timestamp->blockStartMonotonicUs = timestamp->blockEndMonotonicUs - 2000u;
    }
    nextSampleIndex_ += kFrameSamples;
    return true;
  }
  void allowFrames(uint32_t frames) { framesLeft_ = frames; }

 private:
  uint32_t framesLeft_ = 0;
  uint64_t nextSampleIndex_ = 0;
};

// Captures each published frame's audio bytes; completes synchronously.
class CapturingTransport final : public mmpr::IUplinkTransport {
 public:
  explicit CapturingTransport(size_t bytesPerSample) : bytesPerSample_(bytesPerSample) {}
  bool beginBinaryStoreForwardPublish(
      const mmpr::NodeDescriptor&,
      const std::vector<mmpr::AudioFrame>& frames,
      const std::vector<const mmpr::EnvironmentalSample*>&,
      bool,
      bool,
      mmpr::PublishResult& immediateResult) override {
    for (const mmpr::AudioFrame& frame : frames) {
      const uint8_t* bytes = reinterpret_cast<const uint8_t*>(frame.interleavedSamples);
      samplesPerChannel.push_back(frame.samplesPerChannel);
      formats.push_back(frame.audioSampleFormat);
      hasPositionFix.push_back(frame.hasPositionFixSection);
      positionFixes.push_back(frame.positionFix);
      startSampleIndex.push_back(frame.startSampleIndex);
      publishedBytes.emplace_back(bytes, bytes + (frame.samplesPerChannel * frame.channels * bytesPerSample_));
    }
    immediateResult.ok = true;
    immediateResult.statusCode = 200;
    return false;
  }
  bool pollPublish(mmpr::PublishResult&) override { return false; }
  bool publishInProgress() const override { return false; }
  void cancelPublish() override {}
  void setBackgroundPollCallback(BackgroundPollCallback, void*) override {}
  const std::string& endpointUrl() const override { return url_; }

  std::vector<std::vector<uint8_t>> publishedBytes;
  std::vector<size_t> samplesPerChannel;
  std::vector<uint64_t> startSampleIndex;
  std::vector<mmpr::WireAudioSampleFormat> formats;
  std::vector<bool> hasPositionFix;
  std::vector<mmpr::WirePositionFix> positionFixes;

 private:
  size_t bytesPerSample_;
  std::string url_ = "host://test";
};

const mmpr::Vec3 kOffsets[kChannels] = {{0, 0, 0}, {0.1f, 0, 0}, {0, 0.1f, 0}, {0, 0, 0.1f}};
const mmpr::NodeDescriptor kDescriptor = {
    "host-node", mmpr::NodeType::kSirithTetra, false, mmpr::makeGeoPoint(0, 0, 0), kOffsets, kChannels,
    nullptr, 0, "host", "test", "", "", 0};

struct RunResult {
  bool started = false;
  CapturingTransport transport;
  explicit RunResult(size_t bytesPerSample) : transport(bytesPerSample) {}
};

void runRunner(
    const mmpr::WireAudioSampleFormat& format,
    uint32_t frames,
    RunResult& result,
    const mmpr::WirePositionFix* positionFix = nullptr) {
  PatternSource source;
  mmpr::NodeClock clock;
  mmpr::NodeRunner runner(
      kDescriptor, source, result.transport, clock,
      /*logEveryFrames=*/0, /*environmentalSource=*/nullptr,
      /*maxPacketSamplesPerChannel=*/kFrameSamples, /*publishFailureBackoffMs=*/0,
      /*publishBatchFrames=*/1, /*publishBatchByteBudget=*/0, /*usePublishBatchByteBudget=*/false,
      /*queueSlots=*/8, /*publishBatchMaxRetries=*/1, /*enableClockHoldoverMaintenance=*/false,
      format);
  if (positionFix != nullptr) {
    runner.setReportedPositionFix(*positionFix);
  }
  result.started = runner.begin(/*syncNtp=*/false);
  check(runner.wireSampleFormat() == format, "runner exposes its wire format");
  if (!result.started) {
    return;
  }
  source.allowFrames(frames);
  for (uint32_t i = 0; i < frames * 4u; ++i) {
    runner.loopOnce();
  }
}

void testLegacyBytesUnchanged() {
  RunResult result(2);
  runRunner(mmpr::kLegacyWireAudioSampleFormat, 6, result);
  check(result.started, "legacy runner starts");
  check(result.transport.publishedBytes.size() >= 5, "legacy frames published");
  bool exact = true;
  for (size_t f = 0; f < result.transport.publishedBytes.size(); ++f) {
    const std::vector<uint8_t>& bytes = result.transport.publishedBytes[f];
    exact &= result.transport.samplesPerChannel[f] == kFrameSamples;
    exact &= bytes.size() == kFrameSamples * kChannels * 2u;
    for (size_t i = 0; exact && i < kFrameSamples; ++i) {
      for (uint8_t c = 0; c < kChannels; ++c) {
        const uint16_t expected =
            static_cast<uint16_t>(patternSample(result.transport.startSampleIndex[f] + i, c));
        const size_t at = ((i * kChannels) + c) * 2u;
        exact &= bytes[at] == (expected & 0xFFu) && bytes[at + 1] == (expected >> 8);
      }
    }
  }
  check(exact, "legacy published bytes are the int16 samples, little-endian");
}

void testPcm24() {
  RunResult result(3);
  runRunner(mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kPcm24Packed, 0), 6, result);
  check(result.started, "pcm24 runner starts");
  bool exact = !result.transport.publishedBytes.empty();
  for (size_t f = 0; f < result.transport.publishedBytes.size(); ++f) {
    const std::vector<uint8_t>& bytes = result.transport.publishedBytes[f];
    exact &= result.transport.samplesPerChannel[f] == kFrameSamples;
    exact &= bytes.size() == kFrameSamples * kChannels * 3u;
    for (size_t i = 0; exact && i < kFrameSamples; ++i) {
      for (uint8_t c = 0; c < kChannels; ++c) {
        const int32_t expected = patternSample(result.transport.startSampleIndex[f] + i, c) * 256;
        exact &= mmpr::unpackPcm24leToSigned24(bytes.data() + (((i * kChannels) + c) * 3u)) == expected;
      }
    }
  }
  check(exact, "pcm24 published bytes are widened pcm24le");
  bool labelled = !result.transport.formats.empty();
  for (const mmpr::WireAudioSampleFormat& format : result.transport.formats) {
    labelled &= format.bitsPerSample == 24;
  }
  check(labelled, "pcm24 frames carry audioSampleFormat bits=24");
}

void testLegacyFramesCarryNoPositionFixUntilReported() {
  RunResult result(2);
  runRunner(mmpr::kLegacyWireAudioSampleFormat, 2, result);
  bool none = !result.transport.hasPositionFix.empty();
  for (bool has : result.transport.hasPositionFix) {
    none &= !has;
  }
  check(none, "no position fix section before setReportedPositionFix");
  for (const mmpr::WireAudioSampleFormat& format : result.transport.formats) {
    check(format.isLegacy(), "legacy frames labelled legacy");
  }
}

void testReportedPositionFixReachesFrames() {
  mmpr::GpsPositionFix gps;
  gps.hasFix = true;
  gps.latitudeDeg = 47.6205123456789;
  gps.longitudeDeg = -122.3493123456789;
  gps.hasSatellitesUsed = true;
  gps.satellitesUsed = 9;
  const mmpr::WirePositionFix fix = mmpr::makeWirePositionFix(&gps, true, 120.0f);
  RunResult result(2);
  runRunner(mmpr::kLegacyWireAudioSampleFormat, 2, result, &fix);
  bool carried = !result.transport.hasPositionFix.empty();
  for (size_t i = 0; i < result.transport.hasPositionFix.size(); ++i) {
    const mmpr::WirePositionFix& got = result.transport.positionFixes[i];
    carried &= result.transport.hasPositionFix[i] && got.flags == fix.flags &&
               got.latitudeDeg == fix.latitudeDeg && got.longitudeDeg == fix.longitudeDeg &&
               got.bakedHeadingDeg == 120.0f && got.satellitesUsed == 9;
  }
  check(carried, "reported position fix reaches every frame");
}

void testMode1RefusedByPcm16Source() {
  RunResult result(2);
  runRunner(mmpr::makeWireAudioSampleFormat(mmpr::WireSampleMode::kPcm16GainShiftTpdfDither, 4), 2, result);
  check(!result.started, "mode 1 refused by a pcm16-native source");
  check(result.transport.publishedBytes.empty(), "nothing published after refusal");
}

}  // namespace

int main() {
  testLegacyBytesUnchanged();
  testPcm24();
  testMode1RefusedByPcm16Source();
  testLegacyFramesCarryNoPositionFixUntilReported();
  testReportedPositionFixReachesFrames();
  if (failures == 0) {
    std::printf("test_node_runner_wire_bytes: all checks passed\n");
  }
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
