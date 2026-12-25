#pragma once

// Host stand-in for the lwIP raw-TCP and CYW43 calls HttpFramePublisher makes,
// backed by one scripted network. Everything happens inside cyw43_arch_poll(),
// as on the Pico's polled lwIP build.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

using err_t = int8_t;
using u8_t = uint8_t;
using u16_t = uint16_t;

// Values match lwip/err.h.
inline constexpr err_t ERR_OK = 0;
inline constexpr err_t ERR_MEM = -1;
inline constexpr err_t ERR_TIMEOUT = -3;
inline constexpr err_t ERR_RTE = -4;
inline constexpr err_t ERR_INPROGRESS = -5;
inline constexpr err_t ERR_CONN = -11;
inline constexpr err_t ERR_ABRT = -13;
inline constexpr err_t ERR_RST = -14;
inline constexpr err_t ERR_CLSD = -15;
inline constexpr err_t ERR_ARG = -16;

struct ip_addr_t {
  uint32_t addr = 0;
};
#define IP_GET_TYPE(address) ((void)(address), 0)

struct pbuf {
  pbuf* next;
  void* payload;
  u16_t tot_len;
  u16_t len;
};

struct tcp_pcb;
using tcp_connected_fn = err_t (*)(void*, tcp_pcb*, err_t);
using tcp_recv_fn = err_t (*)(void*, tcp_pcb*, pbuf*, err_t);
using tcp_sent_fn = err_t (*)(void*, tcp_pcb*, u16_t);
using tcp_poll_fn = err_t (*)(void*, tcp_pcb*);
using tcp_err_fn = void (*)(void*, err_t);
using dns_found_callback = void (*)(const char*, const ip_addr_t*, void*);

struct tcp_pcb {
  void* arg = nullptr;
  tcp_connected_fn connected = nullptr;
  tcp_recv_fn recv = nullptr;
  tcp_sent_fn sent = nullptr;
  tcp_err_fn err = nullptr;
  bool established = false;
  size_t unackedBytes = 0;
  std::string received;
};

struct FakeNetwork {
  enum class Connect { kAccept, kRefuse, kNoAnswer };
  enum class Reply { kHttpStatus, kSilent, kReset, kGarbage };

  bool wifiUp = true;
  bool dnsWorks = true;
  bool pcbAvailable = true;
  bool routeExists = true;
  Connect connect = Connect::kAccept;
  Reply reply = Reply::kHttpStatus;
  int httpStatus = 202;

  tcp_pcb* pcb = nullptr;
  uint32_t requestsAnswered = 0;

  void dropPcb() {
    delete pcb;
    pcb = nullptr;
  }
  // lwIP frees the pcb before calling the error callback.
  void resetConnection() {
    const tcp_err_fn onError = pcb->err;
    void* const arg = pcb->arg;
    dropPcb();
    if (onError != nullptr) {
      onError(arg, ERR_RST);
    }
  }
  void poll() {
    if (pcb == nullptr) {
      return;
    }
    if (!pcb->established) {
      if (connect == Connect::kRefuse) {
        resetConnection();
      } else if (connect == Connect::kAccept) {
        pcb->established = true;
        pcb->connected(pcb->arg, pcb, ERR_OK);
      }
      return;
    }
    if (pcb->unackedBytes > 0) {
      const u16_t acked = static_cast<u16_t>(std::min<size_t>(pcb->unackedBytes, 1460));
      pcb->unackedBytes -= acked;
      if (pcb->sent != nullptr) {
        pcb->sent(pcb->arg, pcb, acked);
      }
      return;
    }
    answerCompleteRequest();
  }
  void answerCompleteRequest() {
    const size_t headerEnd = pcb->received.find("\r\n\r\n");
    const size_t lengthAt = pcb->received.find("Content-Length: ");
    if (headerEnd == std::string::npos || lengthAt == std::string::npos) {
      return;
    }
    const size_t bodyBytes = std::strtoul(pcb->received.c_str() + lengthAt + 16, nullptr, 10);
    if (pcb->received.size() < headerEnd + 4 + bodyBytes || reply == Reply::kSilent) {
      return;
    }
    pcb->received.clear();
    if (reply == Reply::kReset) {
      resetConnection();
      return;
    }
    ++requestsAnswered;
    std::string text = reply == Reply::kGarbage
        ? std::string("nonsense\r\n\r\n")
        : "HTTP/1.1 " + std::to_string(httpStatus) + " X\r\nContent-Length: 2\r\n\r\n{}";
    pbuf* const p = new pbuf{nullptr, std::malloc(text.size()), static_cast<u16_t>(text.size()),
                             static_cast<u16_t>(text.size())};
    std::memcpy(p->payload, text.data(), text.size());
    pcb->recv(pcb->arg, pcb, p, ERR_OK);
    if (reply == Reply::kGarbage && pcb != nullptr) {
      pcb->recv(pcb->arg, pcb, nullptr, ERR_OK);
    }
  }
};

inline FakeNetwork& fakeNetwork() {
  static FakeNetwork network;
  return network;
}

inline u8_t pbuf_free(pbuf* p) {
  std::free(p->payload);
  delete p;
  return 1;
}

inline int ipaddr_aton(const char* text, ip_addr_t*) { return text[0] >= '0' && text[0] <= '9' ? 1 : 0; }
inline err_t dns_gethostbyname(const char*, ip_addr_t*, dns_found_callback, void*) {
  return fakeNetwork().dnsWorks ? ERR_OK : ERR_INPROGRESS;
}

inline tcp_pcb* tcp_new_ip_type(int) {
  if (!fakeNetwork().pcbAvailable) {
    return nullptr;
  }
  return fakeNetwork().pcb = new tcp_pcb();
}
inline void tcp_arg(tcp_pcb* pcb, void* arg) { pcb->arg = arg; }
inline void tcp_recv(tcp_pcb* pcb, tcp_recv_fn fn) { pcb->recv = fn; }
inline void tcp_sent(tcp_pcb* pcb, tcp_sent_fn fn) { pcb->sent = fn; }
inline void tcp_poll(tcp_pcb*, tcp_poll_fn, u8_t) {}
inline void tcp_err(tcp_pcb* pcb, tcp_err_fn fn) { pcb->err = fn; }
inline void tcp_nagle_disable(tcp_pcb*) {}
inline void tcp_recved(tcp_pcb*, u16_t) {}
inline err_t tcp_output(tcp_pcb*) { return ERR_OK; }
inline u16_t tcp_sndbuf(tcp_pcb* pcb) { return static_cast<u16_t>((8 * 1460) - pcb->unackedBytes); }
#define TCP_WRITE_FLAG_COPY 0x01
inline err_t tcp_write(tcp_pcb* pcb, const void* data, u16_t bytes, u8_t) {
  pcb->received.append(static_cast<const char*>(data), bytes);
  pcb->unackedBytes += bytes;
  return ERR_OK;
}
inline err_t tcp_connect(tcp_pcb* pcb, const ip_addr_t*, u16_t, tcp_connected_fn fn) {
  if (!fakeNetwork().routeExists) {
    return ERR_RTE;
  }
  pcb->connected = fn;
  return ERR_OK;
}
inline err_t tcp_close(tcp_pcb*) {
  fakeNetwork().dropPcb();
  return ERR_OK;
}
inline void tcp_abort(tcp_pcb*) { fakeNetwork().dropPcb(); }

struct cyw43_t {};
inline cyw43_t cyw43_state;
#define CYW43_ITF_STA 0
#define CYW43_LINK_DOWN 0
#define CYW43_LINK_UP 3
inline int cyw43_tcpip_link_status(cyw43_t*, int) {
  return fakeNetwork().wifiUp ? CYW43_LINK_UP : CYW43_LINK_DOWN;
}
inline void cyw43_arch_poll() { fakeNetwork().poll(); }
