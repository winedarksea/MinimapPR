"""Just enough MQTT 3.1.1 broker to record what real client processes publish.

A fake at ``bridge._build_transport`` cannot reach into a child process, so the
split-mode tests need something on a TCP port. It answers CONNECT, PUBLISH
(QoS 0-2) and PINGREQ, and keeps the retained set a new subscriber would see.
"""

from __future__ import annotations

import socketserver
import threading

_CONNECT, _PUBLISH, _PUBREL, _PINGREQ, _DISCONNECT = 1, 3, 6, 12, 14


class _FakeMqttSession(socketserver.StreamRequestHandler):
    def _read_packet(self) -> tuple[int, bytes] | None:
        first = self.rfile.read(1)
        if not first:
            return None
        length, shift = 0, 0
        while True:
            digit = self.rfile.read(1)[0]
            length |= (digit & 0x7F) << shift
            shift += 7
            if not digit & 0x80:
                return first[0], self.rfile.read(length)

    def handle(self) -> None:
        broker: FakeMqttBroker = self.server.broker  # type: ignore[attr-defined]
        try:
            while (packet := self._read_packet()) is not None:
                header, body = packet
                kind = header >> 4
                if kind == _CONNECT:
                    broker.record_connect(body)
                    self.wfile.write(b"\x20\x02\x00\x00")
                elif kind == _PUBLISH:
                    self._handle_publish(broker, header, body)
                elif kind == _PUBREL:
                    self.wfile.write(b"\x70\x02" + body[:2])
                elif kind == _PINGREQ:
                    self.wfile.write(b"\xd0\x00")
                elif kind == _DISCONNECT:
                    return
        except (ConnectionError, IndexError):
            return

    def _handle_publish(self, broker: "FakeMqttBroker", header: int, body: bytes) -> None:
        topic_end = 2 + int.from_bytes(body[:2], "big")
        topic = body[2:topic_end].decode("utf-8")
        qos = (header >> 1) & 0x03
        packet_id = body[topic_end : topic_end + 2] if qos else b""
        payload = body[topic_end + len(packet_id) :].decode("utf-8")
        broker.record_publish(topic, payload, retain=bool(header & 0x01))
        if qos:
            self.wfile.write((b"\x40\x02" if qos == 1 else b"\x50\x02") + packet_id)


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


class FakeMqttBroker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._published: list[tuple[str, str]] = []
        self._retained: dict[str, str] = {}
        self.connect_count = 0
        self.connect_packets: list[bytes] = []
        self._server = _Server(("127.0.0.1", 0), _FakeMqttSession)
        self._server.broker = self  # type: ignore[attr-defined]
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "FakeMqttBroker":
        self._thread.start()
        return self

    def __exit__(self, *_exc_info) -> None:
        self._server.shutdown()
        self._server.server_close()

    def record_connect(self, body: bytes) -> None:
        with self._lock:
            self.connect_count += 1
            self.connect_packets.append(body)

    def record_publish(self, topic: str, payload: str, *, retain: bool) -> None:
        with self._lock:
            self._published.append((topic, payload))
            if retain and payload:
                self._retained[topic] = payload
            elif retain:
                self._retained.pop(topic, None)

    def retained(self) -> dict[str, str]:
        with self._lock:
            return dict(self._retained)

    def count_for(self, topic: str) -> int:
        with self._lock:
            return sum(1 for published_topic, _ in self._published if published_topic == topic)
