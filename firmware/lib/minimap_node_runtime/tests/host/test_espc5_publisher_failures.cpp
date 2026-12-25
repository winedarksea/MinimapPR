// Host test: the ESP32-C5 bridge publisher names each bridge reply correctly
// and keeps audio through short outages. SpiHostLink is replaced at link time.

#include "uplink_test_support.h"

#include "mmpr/EspC5Frame.h"
#include "mmpr/EspC5Publisher.h"
#include "mmpr/SpiHostLink.h"

using namespace uplink_test;
using mmpr::PublishFailureStage;
using mmpr::PublishResult;

namespace {

struct FakeBridge {
  bool replies = true;
  bool corruptReply = false;
  int32_t statusCode = 202;
  std::vector<uint8_t> pendingReply;
};
FakeBridge bridge;

}  // namespace

namespace mmpr {

SpiHostLink::SpiHostLink(const SpiHostLinkConfig& config) : config_(config) {}
void SpiHostLink::begin() { began_ = true; }
void SpiHostLink::sendFrame(const std::vector<uint8_t>& encodedFrame) {
  EspC5Frame request;
  size_t consumed = 0;
  if (!bridge.replies ||
      decodeEspC5Frame(encodedFrame.data(), encodedFrame.size(), request, consumed) != EspC5DecodeStatus::kOk) {
    return;
  }
  bridge.pendingReply.clear();
  encodePostStatusFrame(request.seq, bridge.statusCode >= 200 && bridge.statusCode < 300, bridge.statusCode,
                        bridge.pendingReply);
  if (bridge.corruptReply) {
    bridge.pendingReply.back() ^= 0xFFu;
  }
}
bool SpiHostLink::responseReady() const { return !bridge.pendingReply.empty(); }
size_t SpiHostLink::readResponse(std::vector<uint8_t>& outBytes, size_t) {
  const size_t bytes = bridge.pendingReply.size();
  outBytes.insert(outBytes.end(), bridge.pendingReply.begin(), bridge.pendingReply.end());
  bridge.pendingReply.clear();
  return bytes;
}

}  // namespace mmpr

namespace {

constexpr uint32_t kBridgeDeadlineMs = 3000;

PublishResult publishOn(const FakeBridge& script) {
  bridge = script;
  mmpr::SpiHostLink link;
  mmpr::EspC5Publisher publisher("/api/v1/ingest/binary", link, kBridgeDeadlineMs, kEsp32C5Family.requestTimeoutMs);
  return publishOnce(publisher, kEsp32C5Family);
}

FakeBridge answering(int32_t statusCode) {
  FakeBridge script;
  script.statusCode = statusCode;
  return script;
}

void testFailureNames() {
  checkFailure(publishOn(answering(mmpr::kEspC5BridgeStatusNoLink)), -1, PublishFailureStage::kWiFiDisconnected,
               true, "bridge wifi down");
  checkFailure(publishOn(answering(mmpr::kEspC5BridgeStatusConnectFailed)), -3, PublishFailureStage::kConnect, true,
               "bridge connection refused");
  // Every "busy" reply means the bridge discarded the frame unattempted.
  checkFailure(publishOn(answering(mmpr::kEspC5BridgeStatusBusy)), -4, PublishFailureStage::kTimeout, true,
               "bridge busy throughout");

  checkFailure(publishOn(answering(mmpr::kEspC5BridgeStatusTransportError)), -3, PublishFailureStage::kRecv, false,
               "bridge transport error");
  checkFailure(publishOn(answering(mmpr::kEspC5BridgeStatusDeadline)), -4, PublishFailureStage::kTimeout, false,
               "bridge deadline");
  checkFailure(publishOn(answering(400)), 400, PublishFailureStage::kResponseParse, false, "rejected 400");
  checkFailure(publishOn(answering(503)), 503, PublishFailureStage::kRecv, false, "busy 503");

  FakeBridge script;
  script.replies = false;
  checkFailure(publishOn(script), -4, PublishFailureStage::kTimeout, false, "bridge silent");
  script = {};
  script.corruptReply = true;
  checkFailure(publishOn(script), -4, PublishFailureStage::kResponseParse, false, "corrupt reply");
}

void testEncodingFailure() {
  bridge = {};
  mmpr::SpiHostLink link;
  mmpr::EspC5Publisher publisher("/api/v1/ingest/binary", link, kBridgeDeadlineMs, kEsp32C5Family.requestTimeoutMs);
  PublishResult result = {};
  const mmpr::NodeDescriptor descriptor = makeDescriptor(kEsp32C5Family);
  check(!publisher.beginBinaryStoreForwardPublish(descriptor, {}, {}, false, false, result), "empty batch refused");
  checkFailure(result, -2, PublishFailureStage::kResponseParse, false, "encoding");
}

void testOutages() {
  for (const int32_t outageStatus : {mmpr::kEspC5BridgeStatusNoLink, mmpr::kEspC5BridgeStatusConnectFailed}) {
    bridge = {};
    mmpr::SpiHostLink link;
    mmpr::EspC5Publisher publisher(
        "/api/v1/ingest/binary", link, kBridgeDeadlineMs, kEsp32C5Family.requestTimeoutMs);
    RunnerRig rig(kEsp32C5Family, publisher);
    checkShortOutageLosesNothing(
        rig, [&](bool works) { bridge.statusCode = works ? 202 : outageStatus; },
        "c5 bridge status " + std::to_string(outageStatus));
  }
}

}  // namespace

int main() {
  testFailureNames();
  testEncodingFailure();
  testOutages();
  return finish("test_espc5_publisher_failures");
}
