#pragma once

// Shared by the uplink failure tests: a real-time audio source on the fake
// clock, the three node families' buffer shapes, and one outage scenario that
// any IUplinkTransport can be put through behind a real NodeRunner.

#include "mmpr/IUplinkTransport.h"
#include "mmpr/NodeClock.h"
#include "mmpr/NodeRunner.h"
#include "pico/time.h"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

// Linker-script heap bounds read by PlatformTime.h's freeHeapBytes(). Plain
// definitions: each test is one translation unit that includes this once.
extern "C" {
char __end__;
char __HeapLimit;
}

namespace uplink_test {

inline int failures = 0;

inline void check(bool value, const std::string& label) {
  if (!value) {
    ++failures;
    std::printf("FAIL %s\n", label.c_str());
  }
}

inline int finish(const char* testName) {
  std::printf("%s: %s\n", testName, failures == 0 ? "all checks passed" : "FAILED");
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

inline void advanceMs(uint32_t ms) { sleep_ms(ms); }

// Buffer shapes as derived by each node's node_config.h at its default rate.
struct NodeFamily {
  const char* name;
  uint8_t channels;
  uint32_t sampleRateHz;
  size_t frameSamples;
  size_t batchFrames;
  size_t queueSlots;
  uint32_t requestTimeoutMs;

  uint32_t framesToMs(size_t frames) const {
    return static_cast<uint32_t>((static_cast<uint64_t>(frames) * frameSamples * 1000u) / sampleRateHz);
  }
  uint32_t queueMs() const { return framesToMs(queueSlots); }
  uint32_t heldBatchMaxAgeMs() const { return requestTimeoutMs + queueMs(); }
};

inline constexpr NodeFamily kPicoFamily = {"pico-cyw43", 4, 32000, 512, 7, 57, 2000};
inline constexpr NodeFamily kEsp32S3Family = {"esp32-s3", 4, 32000, 512, 7, 19, 326};
inline constexpr NodeFamily kEsp32C5Family = {"esp32-c5", 5, 48000, 512, 5, 53, 3262};

// Produces frames at the pace of the fake clock, so an outage lasting N ms
// costs exactly N ms of audio.
class RealTimeSource final : public mmpr::IAudioSource {
 public:
  explicit RealTimeSource(const NodeFamily& family) : family_(family), startedUs_(time_us_64()) {}
  bool begin() override { return true; }
  uint32_t sampleRateHz() const override { return family_.sampleRateHz; }
  uint8_t channels() const override { return family_.channels; }
  size_t frameSamples() const override { return family_.frameSamples; }
  mmpr::AudioSourceType sourceType() const override { return mmpr::AudioSourceType::kSynthetic; }
  uint32_t availableFrames() const override {
    return !stopped_ && time_us_64() >= sampleCapturedAtUs(nextSampleIndex_ + family_.frameSamples) ? 1u : 0u;
  }
  bool readFrame(int16_t* out, size_t samplesPerChannel, mmpr::AudioCaptureTimestamp* timestamp) override {
    if (availableFrames() == 0) {
      return false;
    }
    for (size_t i = 0; i < samplesPerChannel * family_.channels; ++i) {
      out[i] = static_cast<int16_t>(nextSampleIndex_ + i);
    }
    timestamp->startSampleIndex = nextSampleIndex_;
    timestamp->endSampleIndex = nextSampleIndex_ + samplesPerChannel;
    timestamp->blockStartMonotonicUs = sampleCapturedAtUs(timestamp->startSampleIndex);
    timestamp->blockEndMonotonicUs = sampleCapturedAtUs(timestamp->endSampleIndex);
    nextSampleIndex_ += samplesPerChannel;
    return true;
  }
  uint64_t sampleCapturedAtUs(uint64_t sampleIndex) const {
    return startedUs_ + ((sampleIndex * 1000000ULL) / family_.sampleRateHz);
  }
  void stop() { stopped_ = true; }

 private:
  const NodeFamily& family_;
  uint64_t startedUs_;
  uint64_t nextSampleIndex_ = 0;
  bool stopped_ = false;
};

inline const mmpr::Vec3 kOffsets[8] = {
    {0, 0, 0}, {0.1f, 0, 0}, {0, 0.1f, 0}, {0, 0, 0.1f}, {0.1f, 0.1f, 0}, {}, {}, {}};

inline mmpr::NodeDescriptor makeDescriptor(const NodeFamily& family) {
  return {"host-node", mmpr::NodeType::kSirithTetra, false, mmpr::makeGeoPoint(0, 0, 0), kOffsets,
          family.channels, nullptr, 0, "host", "test", "", "", 0};
}

// A real NodeRunner wired to `transport` with the family's buffers.
struct RunnerRig {
  RunnerRig(const NodeFamily& nodeFamily, mmpr::IUplinkTransport& uplink)
      : family(nodeFamily),
        transport(uplink),
        descriptor(makeDescriptor(nodeFamily)),
        source(nodeFamily),
        runner(descriptor, source, uplink, clock, /*logEveryFrames=*/0, /*environmentalSource=*/nullptr,
               nodeFamily.frameSamples, /*publishFailureBackoffMs=*/0, nodeFamily.batchFrames,
               /*publishBatchByteBudget=*/0, /*usePublishBatchByteBudget=*/false, nodeFamily.queueSlots,
               /*publishBatchMaxRetries=*/1, /*enableClockHoldoverMaintenance=*/false,
               mmpr::kLegacyWireAudioSampleFormat, nodeFamily.heldBatchMaxAgeMs()) {
    check(runner.begin(/*syncNtp=*/false), std::string(nodeFamily.name) + " runner starts");
  }

  void runForMs(uint32_t durationMs) {
    const uint64_t endUs = time_us_64() + (static_cast<uint64_t>(durationMs) * 1000u);
    while (time_us_64() < endUs) {
      runner.loopOnce();
      if (afterEachLoop) {
        afterEachLoop();
      }
    }
  }

  // Stops capture and lets the queue empty.
  void drain() {
    source.stop();
    runForMs(2000);
  }

  const NodeFamily& family;
  mmpr::IUplinkTransport& transport;
  mmpr::NodeDescriptor descriptor;
  mmpr::NodeClock clock;
  RealTimeSource source;
  mmpr::NodeRunner runner;
  std::function<void()> afterEachLoop;
};

inline mmpr::AudioFrame makeFrame(const NodeFamily& family, const std::vector<int16_t>& samples) {
  mmpr::AudioFrame frame = {};
  frame.startTimeNs = 1000000000ULL;
  frame.endSampleIndex = family.frameSamples;
  frame.endTimeNs = frame.startTimeNs + 16000000ULL;
  frame.sampleRateHz = family.sampleRateHz;
  frame.channels = family.channels;
  frame.interleavedSamples = samples.data();
  frame.samplesPerChannel = family.frameSamples;
  return frame;
}

// One publish through `transport`, polled to completion on the fake clock.
inline mmpr::PublishResult publishOnce(
    mmpr::IUplinkTransport& transport,
    const NodeFamily& family,
    const std::function<void()>& betweenPolls = [] { advanceMs(1); }) {
  const std::vector<int16_t> samples(family.frameSamples * family.channels, 7);
  const std::vector<mmpr::AudioFrame> frames = {makeFrame(family, samples)};
  const mmpr::NodeDescriptor descriptor = makeDescriptor(family);
  mmpr::PublishResult result = {};
  if (!transport.beginBinaryStoreForwardPublish(descriptor, frames, {nullptr}, false, false, result)) {
    return result;
  }
  constexpr int kMaxPolls = 20000;
  for (int i = 0; i < kMaxPolls; ++i) {
    if (transport.pollPublish(result)) {
      return result;
    }
    betweenPolls();
  }
  check(false, std::string(family.name) + " publish never finished");
  return result;
}

inline void checkFailure(
    const mmpr::PublishResult& result,
    int expectedStatus,
    mmpr::PublishFailureStage expectedStage,
    bool expectedBeforeSending,
    const std::string& label) {
  check(!result.ok, label + ": reported as failed");
  const bool matches = result.statusCode == expectedStatus && result.failureStage == expectedStage &&
                       result.linkFailedBeforeSending == expectedBeforeSending;
  check(matches, label + ": status/stage/before-sending");
  if (!matches) {
    std::printf("  got status=%d stage=%u before_sending=%d, expected %d %u %d\n", result.statusCode,
                static_cast<unsigned>(result.failureStage), result.linkFailedBeforeSending ? 1 : 0,
                expectedStatus, static_cast<unsigned>(expectedStage), expectedBeforeSending ? 1 : 0);
  }
}

// The point of the change: a link that refuses work for half the queue depth
// must cost nothing, and must not be hammered meanwhile. Half, because the last
// retry pause (up to 200 ms) also has to fit in the queue.
inline void checkShortOutageLosesNothing(
    RunnerRig& rig,
    const std::function<void(bool linkWorks)>& setLinkWorks,
    const std::string& label) {
  setLinkWorks(true);
  rig.runForMs(500);
  check(rig.runner.stats().framesPublished > 0, label + ": publishes before the outage");
  setLinkWorks(false);
  const uint32_t outageMs = rig.family.queueMs() / 2u;
  rig.runForMs(outageMs);
  const uint64_t heldAttempts = rig.runner.stats().heldPublishAttempts;
  check(heldAttempts > 0, label + ": outage was actually hit");
  check(heldAttempts <= (outageMs / 200u) + 6u, label + ": attempts stay paced during the outage");
  setLinkWorks(true);
  rig.runForMs(1000);
  rig.drain();
  const mmpr::RunnerStats& stats = rig.runner.stats();
  check(stats.discardedBatches == 0 && stats.queueOverflows == 0, label + ": nothing discarded");
  // Packets split at UTC seconds, so blocks and packets cannot be compared 1:1;
  // nothing dropped and nothing left over means everything was published.
  check(stats.framesDropped == 0 && stats.queuedPacketDepth == 0 && stats.activePublishPacketDepth == 0,
        label + ": everything captured was published");
}

}  // namespace uplink_test
