"""The files a session folder holds beside the recordings: the manifest and the alignment tool's input."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

MANIFEST_NAME = "session_manifest.json"
ALIGNMENT_SESSION_NAME = "alignment_session.json"
BUNDLE_NAME = "calibration_bundle.zip"
# Names the alignment tool's session file accepts (calibration/phone_alignment/session_description.py).
# How far the laptop's own clock may be from true time (1-sigma); the alignment tool searches on if it is worse.
LAPTOP_CLOCK_STD_S = 0.5
PHONE_PRIOR_KEYS = ("taped_position_m", "position_std_m", "self_path_m", "self_path_std_m", "speaker_offset_world_m")


def write_json_atomically(path: Path, payload: dict) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(payload, indent=2))
    os.replace(partial, path)


class SessionRecord:
    """The manifest, rewritten after every step so a crash keeps what was known."""

    def __init__(self, directory: Path, payload: dict) -> None:
        self.directory = directory
        self.payload = payload
        self._save_failed = False

    @classmethod
    def load(cls, directory: Path) -> "SessionRecord":
        return cls(directory, json.loads((directory / MANIFEST_NAME).read_text()))

    def save_or_raise(self) -> None:
        write_json_atomically(self.directory / MANIFEST_NAME, self.payload)

    def save(self) -> None:
        """Never raises: a full laptop disk must not keep the phones from being stopped and pulled."""
        try:
            self.save_or_raise()
        except OSError as error:
            if not self._save_failed:
                self._save_failed = True
                self.problem("laptop", f"cannot write the session manifest: {error}")

    def problem(self, source: str, what: str) -> None:
        """Loud at once, and kept."""
        print(f"\n!!! {source}: {what}\n", flush=True)
        self.payload["problems"].append({"source": source, "what": what, "laptop_time_s": time.time()})
        self.save()

    def phone(self, name: str) -> dict:
        return next(entry for entry in self.payload["phones"] if entry["device"] == name)

    def write_alignment_session(self) -> None:
        phones = [
            {"node_id": entry["device"], "run_directory": entry["run_directory"],
             "phone_minus_true_clock_s": entry["phone_minus_laptop_clock_s"], "clock_seed_std_s": LAPTOP_CLOCK_STD_S,
             **{key: entry[key] for key in PHONE_PRIOR_KEYS if entry.get(key) is not None}}
            for entry in self.payload["phones"]
            if entry["pulled"]
        ]
        if phones and self.payload["server"]["bundle"]:
            try:
                write_json_atomically(self.directory / ALIGNMENT_SESSION_NAME, {"bundle": BUNDLE_NAME, "phones": phones})
            except OSError as error:
                self.problem("laptop", f"cannot write {ALIGNMENT_SESSION_NAME} (session-recover writes it): {error}")
