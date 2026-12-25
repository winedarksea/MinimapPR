// Host test: the ESP32-S3 publisher (real sockets against a loopback server)
// names each failure correctly and keeps audio through short outages.

#include "uplink_test_support.h"

#include "mmpr/EspHttpFramePublisher.h"
#include "mmpr/EspWiFiSupport.h"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <memory>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

using namespace uplink_test;
using mmpr::PublishFailureStage;
using mmpr::PublishResult;

namespace {
std::atomic<bool> wifiUp{true};
}  // namespace

namespace mmpr {
bool espWiFiConnected() { return wifiUp.load(); }
int8_t espWiFiRssiDbm() { return -50; }
}  // namespace mmpr

namespace {

// Real-time socket timeout; the fake clock does not drive the kernel.
constexpr uint32_t kSocketTimeoutMs = 150;

int openLoopbackSocket(uint16_t& port) {
  const int fd = socket(AF_INET, SOCK_STREAM, 0);
  const int reuse = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
  sockaddr_in address = {};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  address.sin_port = htons(port);
  check(bind(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "bind loopback");
  socklen_t length = sizeof(address);
  getsockname(fd, reinterpret_cast<sockaddr*>(&address), &length);
  port = ntohs(address.sin_port);
  return fd;
}

// One-connection-at-a-time HTTP server.
class LoopbackServer {
 public:
  enum class Reply { kHttpStatus, kSilent, kReset, kGarbage };

  explicit LoopbackServer(uint16_t requestedPort = 0, Reply reply = Reply::kHttpStatus, int httpStatus = 202)
      : port(requestedPort), reply_(reply), httpStatus_(httpStatus) {
    listener_ = openLoopbackSocket(port);
    listen(listener_, 4);
    thread_ = std::thread([this] { run(); });
  }
  ~LoopbackServer() {
    stopping_ = true;
    thread_.join();
    close(listener_);
  }

  uint16_t port;

 private:
  static bool readable(int fd) {
    pollfd waiting = {fd, POLLIN, 0};
    return poll(&waiting, 1, 5) > 0;
  }
  void run() {
    while (!stopping_) {
      if (readable(listener_)) {
        const int client = accept(listener_, nullptr, nullptr);
        serve(client);
        close(client);
      }
    }
  }
  void serve(int client) {
    std::string received;
    while (!stopping_) {
      if (!readable(client)) {
        continue;
      }
      char buffer[65536];
      const ssize_t bytes = recv(client, buffer, sizeof(buffer), 0);
      if (bytes <= 0) {
        return;
      }
      received.append(buffer, static_cast<size_t>(bytes));
      const size_t headerEnd = received.find("\r\n\r\n");
      const size_t lengthAt = received.find("Content-Length: ");
      if (headerEnd == std::string::npos || lengthAt == std::string::npos ||
          received.size() < headerEnd + 4 + std::strtoul(received.c_str() + lengthAt + 16, nullptr, 10)) {
        continue;
      }
      received.clear();
      if (reply_ == Reply::kSilent) {
        continue;
      }
      if (reply_ == Reply::kReset) {
        const linger abortOnClose = {1, 0};
        setsockopt(client, SOL_SOCKET, SO_LINGER, &abortOnClose, sizeof(abortOnClose));
        return;
      }
      const std::string text = reply_ == Reply::kGarbage
          ? std::string("nonsense nonsense\r\n\r\n")
          : "HTTP/1.1 " + std::to_string(httpStatus_) + " X\r\nContent-Length: 2\r\n\r\n{}";
      send(client, text.data(), text.size(), MSG_NOSIGNAL);
    }
  }

  Reply reply_;
  int httpStatus_;
  int listener_ = -1;
  std::atomic<bool> stopping_{false};
  std::thread thread_;
};

// Leaked on purpose: like the firmware, its task runs until the process ends.
mmpr::EspHttpFramePublisher& startPublisher(const std::string& baseUrl) {
  std::string& keptUrl = *new std::string(baseUrl);
  mmpr::EspHttpPublisherConfig config;
  config.serverBaseUrl = keptUrl.c_str();
  config.timeoutMs = kSocketTimeoutMs;
  mmpr::EspHttpFramePublisher& publisher = *new mmpr::EspHttpFramePublisher(config);
  check(publisher.begin(), "publisher task starts");
  return publisher;
}

std::string loopbackUrl(uint16_t port) { return "http://127.0.0.1:" + std::to_string(port); }

void waitRealMs() { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }

PublishResult publishTo(uint16_t port) {
  return publishOnce(startPublisher(loopbackUrl(port)), kEsp32S3Family, waitRealMs);
}

PublishResult publishTo(LoopbackServer::Reply reply, int httpStatus = 202) {
  LoopbackServer server(0, reply, httpStatus);
  return publishTo(server.port);
}

void testNothingWasSent() {
  LoopbackServer server;
  wifiUp = false;
  checkFailure(publishTo(server.port), -1, PublishFailureStage::kWiFiDisconnected, true, "wifi down");
  wifiUp = true;

  uint16_t closedPort = 0;
  const int notListening = openLoopbackSocket(closedPort);
  checkFailure(publishTo(closedPort), -3, PublishFailureStage::kConnect, true, "connection refused");
  close(notListening);

  checkFailure(publishOnce(startPublisher("http://name.invalid:8081"), kEsp32S3Family, waitRealMs), -3,
               PublishFailureStage::kDns, true, "dns");
}

// A full accept queue leaves further connects unanswered, like a black hole.
void testConnectTimeout() {
  uint16_t port = 0;
  const int listener = openLoopbackSocket(port);
  listen(listener, 0);
  std::vector<int> fillers;
  for (int i = 0; i < 4; ++i) {
    const int filler = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    sockaddr_in address = {};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(port);
    (void)connect(filler, reinterpret_cast<sockaddr*>(&address), sizeof(address));
    fillers.push_back(filler);
  }
  checkFailure(publishTo(port), -4, PublishFailureStage::kTimeout, true, "connect timeout");
  for (const int filler : fillers) {
    close(filler);
  }
  close(listener);
}

void testMayHaveBeenSentOrIsHopeless() {
  using Reply = LoopbackServer::Reply;
  checkFailure(publishTo(Reply::kReset), -3, PublishFailureStage::kRecv, false, "reset after sending");
  checkFailure(publishTo(Reply::kSilent), -4, PublishFailureStage::kTimeout, false, "no reply");
  checkFailure(publishTo(Reply::kGarbage), -4, PublishFailureStage::kResponseParse, false, "malformed reply");
  checkFailure(publishTo(Reply::kHttpStatus, 400), 400, PublishFailureStage::kResponseParse, false, "rejected 400");
  checkFailure(publishTo(Reply::kHttpStatus, 503), 503, PublishFailureStage::kRecv, false, "busy 503");

  PublishResult result = {};
  LoopbackServer server;
  const mmpr::NodeDescriptor descriptor = makeDescriptor(kEsp32S3Family);
  check(!startPublisher(loopbackUrl(server.port))
             .beginBinaryStoreForwardPublish(descriptor, {}, {}, false, false, result),
        "empty batch refused");
  checkFailure(result, -2, PublishFailureStage::kResponseParse, false, "encoding");
}

void testOutages() {
  for (const bool serverStops : {false, true}) {
    auto server = std::make_unique<LoopbackServer>();
    const uint16_t port = server->port;
    mmpr::EspHttpFramePublisher& publisher = startPublisher(loopbackUrl(port));
    RunnerRig rig(kEsp32S3Family, publisher);
    // Requests take real time but no fake time, so the result is repeatable.
    rig.afterEachLoop = [&] {
      for (int i = 0; i < 1000 && publisher.publishInProgress(); ++i) {
        waitRealMs();
        rig.runner.loopOnce();
      }
    };
    checkShortOutageLosesNothing(
        rig,
        [&](bool works) {
          if (!serverStops) {
            wifiUp = works;
          } else if (!works) {
            server.reset();
          } else if (server == nullptr) {
            server = std::make_unique<LoopbackServer>(port);
          }
        },
        serverStops ? "s3 server stopped" : "s3 wifi down");
    wifiUp = true;
  }
}

}  // namespace

int main() {
  testNothingWasSent();
  testConnectTimeout();
  testMayHaveBeenSentOrIsHopeless();
  testOutages();
  return finish("test_esp_wifi_publisher_failures");
}
