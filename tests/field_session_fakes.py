"""A pretend adb program and capture server for the field-session runner."""

from __future__ import annotations

import json
import sys
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Run as `adb`; state and injected faults live in $FAKE_ADB_STATE (one json per serial).
FAKE_ADB = r'''
import json, os, sys, time
from pathlib import Path

state_directory = Path(os.environ["FAKE_ADB_STATE"])
arguments = sys.argv[1:]
assert arguments[0] == "-s", arguments
serial, verb, rest = arguments[1], arguments[2], arguments[3:]
path = state_directory / f"{serial}.json"
phone = json.loads(path.read_text()) if path.exists() else {"running": False, "volume": 12, "calls": []}
faults = json.loads((state_directory / "faults.json").read_text()).get(serial, {})
command = " ".join(rest)
phone["calls"].append(f"{verb} {command}")

def done(output="", code=0):
    path.write_text(json.dumps(phone))
    sys.stdout.write(output)
    sys.exit(code)

gone = faults.get("absent") or (
    "vanish_after_start_s" in faults and phone.get("started_at") and time.time() - phone["started_at"] > faults["vanish_after_start_s"]
    and not (state_directory / "reconnected").exists()
)
if gone:
    sys.stderr.write("error: device not found\n")
    done(code=1)
if verb == "get-state":
    done("device\n")
if verb == "pull":
    source, destination = rest
    name = source.rsplit("/", 1)[1]
    if name == faults.get("pull_breaks_at"):
        Path(destination).write_text("RI")
        sys.stderr.write("error: connection reset\n")
        done(code=1)
    events = [{"type": "emission", "played": True, "emission_index": i} for i in range(faults.get("played", phone["extras"]["emission_count"]))]
    events.append({"type": "gnss_state", "state": "listening"})
    text = "".join(json.dumps(event) + "\n" for event in events)
    Path(destination).write_text({"events.jsonl": text, "session.json": "{}", "capture.wav": "RIFFdata"}[name])
    done()
if command.startswith("pm path"):
    done("package:/data/app/base.apk\n")
if command.startswith("dumpsys package"):
    done(f"      android.permission.RECORD_AUDIO: granted={'false' if faults.get('no_microphone') else 'true'}\n")
if command.startswith("date"):
    done(f"{time.time_ns() + int(faults.get('clock_offset_s', 0) * 1e9)}\n")
if command.startswith("cmd audio get-stream-volume"):
    done(f"AudioManager.getStreamVolume(3) -> {phone['volume']}\n")
if command.startswith("cmd audio set-volume"):
    phone["volume"] = int(command.split()[-1])
    done()
if command.startswith("am start"):
    words = command.split()
    extras = {}
    for flag, key, value in zip(words, words[1:], words[2:]):
        if flag in ("--es", "--ei", "--el", "--ef", "--ez"):
            extras[key] = value if flag == "--es" else float(value) if flag == "--ef" else int(value)
    component = words[words.index("-n") + 1]
    if not faults.get("start_fails"):
        phone.update(running=True, extras=extras, started_at=time.time())
    else:
        phone.update(extras=extras)
    done(f"Status: ok\nActivity: {component}\n")
if command.startswith("am broadcast"):
    if "CHIRP_LAB_STOP" in command and not faults.get("ignores_stop"):
        phone["running"] = False
        phone["stopped_at"] = time.time()
    done("Broadcast completed: result=0\n")
if command.startswith("dumpsys activity service"):
    stop_was_asked = any("CHIRP_LAB_STOP" in call for call in phone["calls"])
    if faults.get("status_fails_after_stop") and stop_was_asked:
        sys.stderr.write("error: closed\n")
        done(code=1)
    if faults.get("first_run_status_fails") and phone.get("extras") and not phone.get("status_failed"):
        phone["status_failed"] = True
        sys.stderr.write("error: closed\n")
        done(code=1)
    if faults.get("one_status_fails_while_recording") and phone.get("seen_running") and not phone.get("status_failed"):
        phone["status_failed"] = True
        sys.stderr.write("error: closed\n")
        done(code=1)
    phone["seen_running"] = phone["running"]
    if not phone.get("extras"):
        done("(nothing)\n")
    status = {"run_id": phone["extras"]["run_id"], "running": phone["running"], "failure": "boom" if faults.get("start_fails") else None}
    if "playback_dies_after_s" in faults and time.time() - phone.get("started_at", time.time()) > faults["playback_dies_after_s"]:
        status["failure"] = "playback died"
    done(f"    CHIRP_LAB_STATUS {json.dumps(status)}\n")
done()
'''


def install_fake_adb(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    program = directory / "adb"
    program.write_text(f"#!{sys.executable} -IS\n{FAKE_ADB}")
    program.chmod(0o755)
    return program


@dataclass
class FakeServer:
    calls: list[tuple[str, str, dict | None]] = field(default_factory=list)
    start_fails: bool = False
    stop_fails: bool = False
    granted_length_s: float | None = None
    bundle_conflicts_before_ready: int = 1
    bundle: bytes = b"PK-fake-bundle"
    state: str = "recording"

    def __post_init__(self) -> None:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:
                pass

            def _reply(self, status: int, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                fake.calls.append(("GET", self.path, None))
                if self.path.endswith("/bundle"):
                    if fake.bundle_conflicts_before_ready > 0:
                        fake.bundle_conflicts_before_ready -= 1
                        return self._reply(409, b"still processing")
                    return self._reply(200, fake.bundle)
                if self.path.endswith("/status"):
                    return self._reply(200, json.dumps({"state": fake.state}).encode())
                return self._reply(200, b"[]")

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                fake.calls.append(("POST", self.path, body))
                if self.path == "/api/v1/capture/start":
                    if fake.start_fails:
                        return self._reply(500, b"no capture for you")
                    return self._reply(200, json.dumps(
                        {"session_id": "server-session-1", "state": "recording", "max_duration_s": fake.granted_length_s}
                    ).encode())
                if fake.stop_fails:
                    return self._reply(500, b"stop broke")
                fake.state = "completed"
                return self._reply(200, json.dumps({"state": "processing"}).encode())

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def posts(self) -> list[str]:
        return [path for method, path, _ in self.calls if method == "POST"]
