// Host test: which failed batches NodeRunner keeps, how it paces retries, and
// when it gives up, for the buffer shape of each node family.

#include "uplink_test_support.h"

#include "mmpr/UplinkFailure.h"

#include <map>
#include <set>
#include <tuple>

using namespace uplink_test;
using mmpr::PublishFailureStage;
using mmpr::PublishResult;

namespace {

struct FailureKind {
  const char* name;
  PublishResult result;
  uint32_t latencyMs;  // 0 = fails synchronously in begin()
};

PublishResult rejected(int httpStatus) {
  PublishResult result = {};
  result.statusCode = httpStatus;
  result.failureStage = mmpr::failureStageForRejectedHttpStatus(httpStatus);
  return result;
}

std::vector<FailureKind> failuresBeforeSending() {
  return {
      {"wifi-down", mmpr::wifiDownFailure(), 0},
      {"refused", mmpr::failedBeforeSending(PublishFailureStage::kConnect, -14), 2},
      {"dns", mmpr::failedBeforeSending(PublishFailureStage::kDns, -3), 0},
  };
}

std::vector<FailureKind> failuresThatMustNotBlockTheQueue(const NodeFamily& family) {
  return {
      {"http-400", rejected(400), 5},
      {"http-413", rejected(413), 5},
      {"http-503", rejected(503), 5},
      {"encoding", mmpr::encodingFailure(), 0},
      {"out-of-memory", mmpr::outOfMemoryFailure(), 0},
      {"reset", mmpr::failedAfterSending(PublishFailureStage::kRecv, -14), 5},
      {"timeout", mmpr::failedAfterSending(PublishFailureStage::kTimeout, -3), family.requestTimeoutMs},
  };
}

struct AttemptedFrame {
  uint64_t sequence;
  uint64_t startSampleIndex;
  uint64_t endSampleIndex;
  uint64_t toaNs;
};

// Plays back one failure (or success), and keeps what the server would keep.
class ScriptedUplink final : public mmpr::IUplinkTransport {
 public:
  bool beginBinaryStoreForwardPublish(
      const mmpr::NodeDescriptor&, const std::vector<mmpr::AudioFrame>& frames,
      const std::vector<const mmpr::EnvironmentalSample*>&, bool, bool, PublishResult& immediate) override {
    std::vector<AttemptedFrame> batch;
    for (const mmpr::AudioFrame& frame : frames) {
      batch.push_back({frame.sequence, frame.startSampleIndex, frame.endSampleIndex, frame.toaNs});
    }
    attempts.push_back(batch);
    pending_ = failure != nullptr ? failure->result : PublishResult{};
    if (failure == nullptr) {
      pending_.ok = true;
      pending_.statusCode = 202;
    }
    if (failure == nullptr || serverKeepsFailedBatch) {
      serverReceived.insert(serverReceived.end(), batch.begin(), batch.end());
    }
    const uint32_t latencyMs = failure != nullptr ? failure->latencyMs : 5u;
    if (latencyMs == 0) {
      immediate = pending_;
      return false;
    }
    finishesAtUs_ = time_us_64() + (static_cast<uint64_t>(latencyMs) * 1000u);
    inFlight_ = true;
    return true;
  }
  bool pollPublish(PublishResult& result) override {
    if (!inFlight_ || time_us_64() < finishesAtUs_) {
      return false;
    }
    inFlight_ = false;
    result = pending_;
    return true;
  }
  bool publishInProgress() const override { return inFlight_; }
  void cancelPublish() override { inFlight_ = false; }
  void setBackgroundPollCallback(BackgroundPollCallback, void*) override {}
  const std::string& endpointUrl() const override { return url_; }

  const FailureKind* failure = nullptr;
  bool serverKeepsFailedBatch = false;
  std::vector<std::vector<AttemptedFrame>> attempts;
  std::vector<AttemptedFrame> serverReceived;

 private:
  PublishResult pending_ = {};
  uint64_t finishesAtUs_ = 0;
  bool inFlight_ = false;
  std::string url_ = "host://scripted";
};

std::string label(const NodeFamily& family, const char* what) { return std::string(family.name) + " " + what; }

// Every sent copy must be stamped with when it was captured, however late.
void checkTimestampsAreCaptureTime(const RunnerRig& rig, const ScriptedUplink& uplink, const std::string& name) {
  uint64_t worstErrorNs = 0;
  for (const auto& batch : uplink.attempts) {
    for (const AttemptedFrame& frame : batch) {
      const uint64_t capturedNs =
          rig.clock.utcAtMonotonicUs(rig.source.sampleCapturedAtUs(frame.startSampleIndex));
      const uint64_t errorNs = frame.toaNs > capturedNs ? frame.toaNs - capturedNs : capturedNs - frame.toaNs;
      worstErrorNs = std::max(worstErrorNs, errorNs);
    }
  }
  check(worstErrorNs <= 1000u, name + ": timestamps are capture time");
}

void testShortOutages(const NodeFamily& family) {
  for (const FailureKind& kind : failuresBeforeSending()) {
    ScriptedUplink uplink;
    RunnerRig rig(family, uplink);
    const std::string name = label(family, kind.name);
    checkShortOutageLosesNothing(
        rig, [&](bool works) { uplink.failure = works ? nullptr : &kind; }, name);
    bool contiguous = !uplink.serverReceived.empty();
    for (size_t i = 0; i < uplink.serverReceived.size(); ++i) {
      contiguous &= uplink.serverReceived[i].sequence == i;
    }
    check(contiguous, name + ": server sees every packet once, in order");
    checkTimestampsAreCaptureTime(rig, uplink, name);
  }
}

void testLongOutageDropsOldAudio(const NodeFamily& family) {
  for (const FailureKind& kind : failuresBeforeSending()) {
    ScriptedUplink uplink;
    RunnerRig rig(family, uplink);
    const std::string name = label(family, kind.name) + " long outage";
    uplink.failure = &kind;
    constexpr uint32_t kOutageMs = 20000;
    rig.runForMs(kOutageMs);
    const size_t attemptsDuringOutage = uplink.attempts.size();
    check(attemptsDuringOutage <= (kOutageMs / 200u) + 6u, name + ": attempts stay paced with a full queue");
    check(rig.runner.stats().queueOverflows > 0, name + ": full queue still drops its oldest audio");
    check(rig.runner.stats().discardedBatches > 0, name + ": held batch expires");
    check(rig.runner.stats().discardedBatches <= (kOutageMs / family.requestTimeoutMs) + 1u,
          name + ": batches are not discarded on the retry budget");
    const uint64_t recoveredAtUs = time_us_64();
    uplink.failure = nullptr;
    rig.runForMs(1000);
    check(!uplink.serverReceived.empty(), name + ": resumes");
    if (!uplink.serverReceived.empty()) {
      const uint64_t oldestCapturedUs =
          rig.source.sampleCapturedAtUs(uplink.serverReceived.front().startSampleIndex);
      constexpr uint32_t kRetryPauseMs = 200;
      check(recoveredAtUs - oldestCapturedUs <= (family.heldBatchMaxAgeMs() + kRetryPauseMs) * 1000ULL,
            name + ": no audio older than the limit is sent");
    }
    checkTimestampsAreCaptureTime(rig, uplink, name);
  }
}

void testOtherFailuresDiscardAfterOneRetry(const NodeFamily& family) {
  for (const FailureKind& kind : failuresThatMustNotBlockTheQueue(family)) {
    ScriptedUplink uplink;
    RunnerRig rig(family, uplink);
    const std::string name = label(family, kind.name);
    uplink.failure = &kind;
    rig.runForMs(1000 + (family.requestTimeoutMs * 5u));
    std::map<uint64_t, int> attemptsByFirstSequence;
    for (const auto& batch : uplink.attempts) {
      ++attemptsByFirstSequence[batch.front().sequence];
    }
    check(attemptsByFirstSequence.size() >= 2, name + ": moves on to newer audio");
    check(attemptsByFirstSequence.begin()->second == 2, name + ": sent once and retried once");
    check(rig.runner.stats().discardedBatches > 0, name + ": batch discarded");
    check(rig.runner.stats().heldPublishAttempts == 0, name + ": never held");
  }
}

// The first copy may have reached the server. The re-sent copy must carry the
// identity the server de-duplicates on (sequence + sample range), unchanged.
void testPossiblyReceivedBatchIsResentWithSameIdentity(const NodeFamily& family) {
  const FailureKind reset = {"reset", mmpr::failedAfterSending(PublishFailureStage::kRecv, -14), 5};
  const FailureKind refused = failuresBeforeSending()[1];
  ScriptedUplink uplink;
  RunnerRig rig(family, uplink);
  const std::string name = label(family, "possibly received");
  uplink.failure = &reset;
  uplink.serverKeepsFailedBatch = true;
  while (uplink.attempts.empty()) {
    rig.runForMs(1);
  }
  uplink.failure = &refused;
  uplink.serverKeepsFailedBatch = false;
  rig.runForMs(family.queueMs() / 4u);
  uplink.failure = nullptr;
  rig.runForMs(1000);
  rig.drain();
  std::set<std::tuple<uint64_t, uint64_t, uint64_t>> identities;
  std::set<uint64_t> sequences;
  for (const AttemptedFrame& frame : uplink.serverReceived) {
    identities.insert({frame.sequence, frame.startSampleIndex, frame.endSampleIndex});
    sequences.insert(frame.sequence);
  }
  check(uplink.serverReceived.size() > sequences.size(), name + ": server did see a duplicate");
  check(identities.size() == sequences.size(), name + ": duplicate has the same identity");
  check(!sequences.empty() && *sequences.begin() == 0 && *sequences.rbegin() + 1 == sequences.size(),
        name + ": nothing lost");
  checkTimestampsAreCaptureTime(rig, uplink, name);
}

// Holding must not refill the retry budget of a batch that may have been sent.
void testHoldDoesNotResetRetryBudget(const NodeFamily& family) {
  const FailureKind reset = {"reset", mmpr::failedAfterSending(PublishFailureStage::kRecv, -14), 5};
  const FailureKind refused = failuresBeforeSending()[1];
  ScriptedUplink uplink;
  RunnerRig rig(family, uplink);
  uplink.failure = &reset;
  while (uplink.attempts.empty()) {
    rig.runForMs(1);
  }
  uplink.failure = &refused;
  while (rig.runner.stats().heldPublishAttempts < 2) {
    rig.runForMs(1);
  }
  check(rig.runner.stats().discardedBatches == 0, label(family, "held after a reset"));
  uplink.failure = &reset;
  const size_t attemptsBefore = uplink.attempts.size();
  while (uplink.attempts.size() < attemptsBefore + 2) {
    rig.runForMs(1);
  }
  check(uplink.attempts.back().front().sequence != uplink.attempts.front().front().sequence,
        label(family, "second possibly-sent failure discards the batch"));
}

void testLongestLoopGap() {
  ScriptedUplink uplink;
  RunnerRig rig(kPicoFamily, uplink);
  advanceMs(5000);  // setup between begin() and the first loop is not a stall
  rig.runForMs(200);
  check(rig.runner.stats().longestLoopGapUs < 100000u, "loop gap ignores time before the first pass");
  check(rig.runner.stats().longestLoopGapUs > 0u, "loop gap measured");
  constexpr uint32_t kStallMs = 4250;
  advanceMs(kStallMs);
  rig.runForMs(200);
  const uint32_t gapUs = rig.runner.stats().longestLoopGapUs;
  check(gapUs >= kStallMs * 1000u && gapUs < (kStallMs + 20u) * 1000u, "loop gap reports the stall");
}

}  // namespace

int main() {
  for (const NodeFamily* family : {&kPicoFamily, &kEsp32S3Family, &kEsp32C5Family}) {
    testShortOutages(*family);
    testLongOutageDropsOldAudio(*family);
    testOtherFailuresDiscardAfterOneRetry(*family);
    testPossiblyReceivedBatchIsResentWithSameIdentity(*family);
    testHoldDoesNotResetRetryBudget(*family);
  }
  testLongestLoopGap();
  return finish("test_runner_uplink_outages");
}
