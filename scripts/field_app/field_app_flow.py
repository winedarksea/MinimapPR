"""Opt-in app-flow steps for scripts/chirp_lab/two_phone_session_e2e.py:
install the debug APK, push the BirdNET model, wake the screens, and play
the test calls while polling SESSION_PICTURE in the background.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from birdnet_v3_label_lookup import REPO_ROOT
from field_test_playlist import PlayableCall
from play_test_calls import PlaybackOptions, play_playlist
# session_picture_pulls puts scripts/chirp_lab on sys.path for chirp_lab_devices.
from session_picture_pulls import DEFAULT_POLL_INTERVAL_S, SessionPicturePoller
from chirp_lab_devices import Device, LabConfig, adb, shell  # noqa: E402

DEFAULT_DEBUG_APK_PATH = REPO_ROOT / "field-app" / "androidApp" / "build" / "outputs" / "apk" / "debug" / "androidApp-debug.apk"
PUSH_MODEL_SCRIPT_PATH = REPO_ROOT / "field-app" / "scripts" / "push_birdnet_model.sh"
INSTALL_TIMEOUT_S = 300
# The 72 MB model over USB 2 takes tens of seconds; Wi-Fi adb much longer.
PUSH_MODEL_TIMEOUT_S = 900
DEFAULT_SETTLE_AFTER_PLAYBACK_S = 10.0


def install_debug_apk(config: LabConfig, device: Device, apk_path: Path) -> None:
    """``-g`` grants RECORD_AUDIO and friends so the run needs no taps."""
    if not apk_path.is_file():
        raise FileNotFoundError(f"debug APK not found: {apk_path} (build it with field-app/scripts/gradlew_local.sh :androidApp:assembleDebug)")
    adb(config, device, "install", "-r", "-g", str(apk_path), timeout_s=INSTALL_TIMEOUT_S)


def push_birdnet_model(config: LabConfig, device: Device, script_path: Path = PUSH_MODEL_SCRIPT_PATH) -> None:
    if not script_path.is_file():
        raise FileNotFoundError(f"{script_path} not found (Phase B writes it)")
    environment = {**os.environ, "ADB": config.adb}
    subprocess.run([str(script_path), device.serial], check=True, timeout=PUSH_MODEL_TIMEOUT_S, env=environment)


def wake_screen(config: LabConfig, device: Device) -> None:
    shell(config, device, "input keyevent KEYCODE_WAKEUP")
    shell(config, device, "wm dismiss-keyguard", check=False)


@dataclass
class BackgroundPlayback:
    """Plays the playlist on a thread while a poller records SESSION_PICTURE
    pulls; keeps polling for ``settle_s`` after the last clip so late
    detections (classifier queue, host clip pulls) are captured."""

    config: LabConfig
    devices_by_role: dict[str, Device]
    playlist: list[PlayableCall]
    options: PlaybackOptions
    playlist_log_path: Path
    pulls_path: Path
    settle_s: float = DEFAULT_SETTLE_AFTER_PLAYBACK_S
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S

    def __post_init__(self) -> None:
        self._thread = threading.Thread(target=self._run, name="field-app-playback", daemon=True)
        self.error: BaseException | None = None

    def _run(self) -> None:
        poller = SessionPicturePoller(self.config, self.devices_by_role, self.pulls_path, self.poll_interval_s)
        poller.start()
        try:
            play_playlist(self.playlist, self.options, self.playlist_log_path)
            time.sleep(self.settle_s)
        except BaseException as error:  # surfaced to the caller via .error
            self.error = error
        finally:
            poller.stop()

    def start(self) -> None:
        self._thread.start()

    @property
    def started(self) -> bool:
        return self._thread.ident is not None

    @property
    def done(self) -> bool:
        return self.started and not self._thread.is_alive()

    def join(self) -> None:
        if self.started:
            self._thread.join()
