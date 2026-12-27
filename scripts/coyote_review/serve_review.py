#!/usr/bin/env python3
"""Serve the local coyote review page on 127.0.0.1 only.

    python -m scripts.coyote_review.serve_review --round 1

The recordings may contain speech, so the address is not configurable. Requests naming any other
host are refused too: otherwise a web page could reach this server through a rebound DNS name.
"""

from __future__ import annotations

import argparse
import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from scripts.coyote_review.answers import AnswerConflictError, AnswerStore
from scripts.coyote_review.common import DEFAULT_DATA_DIRECTORY, load_page_items

LOOPBACK_ADDRESS = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_REQUEST_BYTES = 10_000
_PAGE_PATH = Path(__file__).with_name("review.html")
_MEDIA_PATTERN = re.compile(r"/media/([a-z0-9-]+)\.(call\.wav|raw\.wav|png)")


def make_server(round_directory: Path, answers_path: Path, port: int) -> ThreadingHTTPServer:
    items = [{key: value for key, value in entry.items() if key != "detection_id"} for entry in load_page_items(round_directory)]
    store = AnswerStore(answers_path, {entry["item"]: entry["duration_seconds"] for entry in items})
    known_items = {entry["item"] for entry in items}

    class ReviewHandler(BaseHTTPRequestHandler):
        def log_message(self, *arguments: object) -> None:
            """Quiet: a line per audio request would bury the address printed at start."""

        def _send(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, document: object, status: HTTPStatus = HTTPStatus.OK) -> None:
            self._send(status, "application/json", json.dumps(document).encode())

        def _is_local_request(self) -> bool:
            port_number = self.server.server_address[1]
            if self.headers.get("Host") in (f"{LOOPBACK_ADDRESS}:{port_number}", f"localhost:{port_number}"):
                return True
            self._send_json({"error": "local use only"}, HTTPStatus.FORBIDDEN)
            return False

        def do_GET(self) -> None:  # noqa: N802 - name fixed by http.server
            if not self._is_local_request():
                return
            if self.path == "/":
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", _PAGE_PATH.read_bytes())
                return
            if self.path == "/api/items":
                answers = store.snapshot()
                self._send_json([{**entry, "answer": answers.get(entry["item"])} for entry in items])
                return
            media = _MEDIA_PATTERN.fullmatch(self.path)
            if media and media[1] in known_items:
                body = (round_directory / "media" / f"{media[1]}.{media[2]}").read_bytes()
                self._send(HTTPStatus.OK, "image/png" if media[2] == "png" else "audio/wav", body)
                return
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802 - name fixed by http.server
            if not self._is_local_request():
                return
            length = int(self.headers.get("Content-Length") or 0)
            # A JSON content type forces a CORS preflight, which this server never grants.
            is_json = self.headers.get("Content-Type") == "application/json"
            if self.path != "/api/answer" or not is_json or not 0 < length <= MAX_REQUEST_BYTES:
                self._send_json({"error": "bad request"}, HTTPStatus.BAD_REQUEST)
                return
            try:
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("expected an object")
                self._send_json(store.record(payload))
            except AnswerConflictError as exc:
                self._send_json({"error": str(exc), "current": exc.current}, HTTPStatus.CONFLICT)
            except (ValueError, TypeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    class ReviewServer(ThreadingHTTPServer):
        def server_close(self) -> None:
            super().server_close()
            store.close()

    # A failed bind calls server_close, which releases the answers lock too.
    return ReviewServer((LOOPBACK_ADDRESS, port), ReviewHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIRECTORY)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--answers", type=Path, help="answers file; default is answers.json in the round's folder")
    arguments = parser.parse_args()
    round_directory = arguments.data_dir / f"round{arguments.round}"
    answers_path = arguments.answers or round_directory / "answers.json"
    try:
        server = make_server(round_directory, answers_path, arguments.port)
    except (RuntimeError, OSError) as exc:
        raise SystemExit(f"Not started: {exc}") from exc
    print(f"Open http://localhost:{server.server_address[1]}/  (answers: {answers_path}; Ctrl+C stops)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
