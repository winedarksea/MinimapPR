// Host test: the Pico CYW43 publisher (real HttpFramePublisher on a fake lwIP)
// names each failure correctly and keeps audio through short outages.

#include "uplink_test_support.h"

#include "fake_lwip_network.h"
#include "mmpr/HttpFramePublisher.h"

using namespace uplink_test;
using mmpr::PublishFailureStage;
using mmpr::PublishResult;

namespace {

constexpr const char* kServer = "http://192.0.2.1:8081";
constexpr const char* kPath = "/api/v1/ingest/binary";

PublishResult publishOn(const FakeNetwork& script, const char* server = kServer) {
  fakeNetwork().dropPcb();
  fakeNetwork() = script;
  mmpr::HttpFramePublisher publisher(server, kPath, kPicoFamily.requestTimeoutMs);
  return publishOnce(publisher, kPicoFamily);
}

void testNothingWasSent() {
  FakeNetwork network;
  network.wifiUp = false;
  checkFailure(publishOn(network), -1, PublishFailureStage::kWiFiDisconnected, true, "wifi down");

  network = {};
  network.connect = FakeNetwork::Connect::kRefuse;
  checkFailure(publishOn(network), -3, PublishFailureStage::kConnect, true, "connection refused");

  network = {};
  network.connect = FakeNetwork::Connect::kNoAnswer;
  checkFailure(publishOn(network), -4, PublishFailureStage::kTimeout, true, "connect timeout");

  network = {};
  network.routeExists = false;
  checkFailure(publishOn(network), -3, PublishFailureStage::kConnect, true, "no route");

  network = {};
  network.dnsWorks = false;
  checkFailure(publishOn(network, "http://server.invalid:8081"), -3, PublishFailureStage::kDns, true, "dns");
}

void testMayHaveBeenSentOrIsHopeless() {
  FakeNetwork network;
  network.reply = FakeNetwork::Reply::kReset;
  checkFailure(publishOn(network), -3, PublishFailureStage::kRecv, false, "reset after sending");

  network = {};
  network.reply = FakeNetwork::Reply::kSilent;
  checkFailure(publishOn(network), -4, PublishFailureStage::kTimeout, false, "no reply");

  network = {};
  network.reply = FakeNetwork::Reply::kGarbage;
  checkFailure(publishOn(network), -4, PublishFailureStage::kResponseParse, false, "malformed reply");

  network = {};
  network.httpStatus = 400;
  checkFailure(publishOn(network), 400, PublishFailureStage::kResponseParse, false, "rejected 400");
  network.httpStatus = 503;
  checkFailure(publishOn(network), 503, PublishFailureStage::kRecv, false, "busy 503");

  network = {};
  network.pcbAvailable = false;
  checkFailure(publishOn(network), -6, PublishFailureStage::kResponseParse, false, "no tcp pcb left");
}

// A keep-alive connection that died is only noticed after bytes were written.
void testDeadKeepAliveConnectionCountsAsSent() {
  fakeNetwork() = {};
  mmpr::HttpFramePublisher publisher(kServer, kPath, kPicoFamily.requestTimeoutMs);
  check(publishOnce(publisher, kPicoFamily).ok, "first publish opens the connection");
  fakeNetwork().reply = FakeNetwork::Reply::kReset;
  checkFailure(publishOnce(publisher, kPicoFamily), -3, PublishFailureStage::kRecv, false, "dead keep-alive");
}

void testOutages() {
  for (const bool refused : {false, true}) {
    fakeNetwork().dropPcb();
    fakeNetwork() = {};
    mmpr::HttpFramePublisher publisher(kServer, kPath, kPicoFamily.requestTimeoutMs);
    RunnerRig rig(kPicoFamily, publisher);
    checkShortOutageLosesNothing(
        rig,
        [&](bool works) {
          fakeNetwork().wifiUp = works || refused;
          fakeNetwork().connect = works ? FakeNetwork::Connect::kAccept : FakeNetwork::Connect::kRefuse;
          if (refused && !works && fakeNetwork().pcb != nullptr && fakeNetwork().pcb->established) {
            fakeNetwork().resetConnection();  // the server process stopped
          }
        },
        refused ? "pico server stopped" : "pico wifi down");
  }
}

}  // namespace

int main() {
  testNothingWasSent();
  testMayHaveBeenSentOrIsHopeless();
  testDeadKeepAliveConnectionCountsAsSent();
  testOutages();
  return finish("test_cyw43_publisher_failures");
}
