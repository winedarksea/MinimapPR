#!/usr/bin/env python3
"""Screenshot every session phone, in light and/or dark mode (plan
verification 4.7: every screen, all three phones, both themes).

Each phone: ``adb exec-out screencap -p`` into a timestamped directory,
``<role>_<device>_<theme>[_<screen>].png``. Themes are switched with
``cmd uimode night yes|no`` and the phone's original night mode is restored
afterwards. ``current`` captures without touching the theme.

Examples (from the repo root):
  scripts/field_app/phone_screenshots.py --all-joiners --screen start
  scripts/field_app/phone_screenshots.py --all-joiners --wifi --themes current --screen live
  scripts/field_app/phone_screenshots.py --all-joiners --device-serial pixel3a=192.168.1.24:40123
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
import sys
import time
from pathlib import Path

from session_device_roles import add_device_selection_arguments, session_devices_from_arguments
from chirp_lab_devices import REPO_ROOT, Device, LabConfig, shell  # noqa: E402  (path set by session_device_roles)

THEME_LIGHT = "light"
THEME_DARK = "dark"
THEME_CURRENT = "current"
KNOWN_THEMES = (THEME_LIGHT, THEME_DARK, THEME_CURRENT)
NIGHT_MODE_ARGUMENT_BY_THEME = {THEME_LIGHT: "no", THEME_DARK: "yes"}
# `cmd uimode night` prints "Night mode: yes|no|auto|custom..."; restored verbatim.
NIGHT_MODE_OUTPUT_PATTERN = re.compile(r"Night mode:\s*(\S+)")
RESTORABLE_NIGHT_MODES = ("yes", "no", "auto")
# Activities recreate on a uimode change; give the redraw time to land.
THEME_SETTLE_S = 2.0
SCREENCAP_TIMEOUT_S = 30
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DEFAULT_SCREENSHOT_ROOT = REPO_ROOT / "data" / "field_app" / "screenshots"
FILE_NAME_UNSAFE_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")


def parse_theme_list(text: str) -> list[str]:
    themes = [theme.strip() for theme in text.split(",") if theme.strip()]
    unknown = [theme for theme in themes if theme not in KNOWN_THEMES]
    if not themes or unknown:
        raise ValueError(f"themes must be from {KNOWN_THEMES}, got {text!r}")
    if THEME_CURRENT in themes and len(themes) > 1:
        raise ValueError(f"{THEME_CURRENT!r} cannot be combined with other themes")
    return themes


def parse_night_mode(command_output: str) -> str | None:
    match = NIGHT_MODE_OUTPUT_PATTERN.search(command_output)
    return match.group(1).lower() if match else None


def screenshot_file_name(role: str, device_name: str, theme: str, screen_label: str | None = None) -> str:
    parts = [role, device_name, theme] + ([screen_label] if screen_label else [])
    return FILE_NAME_UNSAFE_PATTERN.sub("-", "_".join(parts)) + ".png"


def timestamped_directory(root: Path, label: str, now: dt.datetime | None = None) -> Path:
    stamp = (now or dt.datetime.now()).strftime("%Y%m%d_%H%M%S")
    return root / FILE_NAME_UNSAFE_PATTERN.sub("-", f"{stamp}_{label}")


def capture_png(config: LabConfig, device: Device) -> bytes:
    """exec-out keeps the PNG binary-clean (``shell`` would mangle line endings)."""
    completed = subprocess.run([config.adb, "-s", device.serial, "exec-out", "screencap", "-p"], capture_output=True, timeout=SCREENCAP_TIMEOUT_S)
    if completed.returncode != 0 or not completed.stdout.startswith(PNG_SIGNATURE):
        raise RuntimeError(f"screencap on {device.name} ({device.serial}) failed: {completed.stderr.decode(errors='replace').strip() or 'not a PNG'}")
    return completed.stdout


def set_night_mode(config: LabConfig, device: Device, night_mode_argument: str) -> None:
    shell(config, device, f"cmd uimode night {night_mode_argument}")


def capture_screenshots_for_themes(
    config: LabConfig, devices_by_role: dict[str, Device], directory: Path, themes: list[str], screen_label: str | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    original_night_modes = {}
    if themes != [THEME_CURRENT]:
        original_night_modes = {role: parse_night_mode(shell(config, device, "cmd uimode night", check=False)) for role, device in devices_by_role.items()}
    try:
        for theme in themes:
            if theme in NIGHT_MODE_ARGUMENT_BY_THEME:
                for device in devices_by_role.values():
                    set_night_mode(config, device, NIGHT_MODE_ARGUMENT_BY_THEME[theme])
                time.sleep(THEME_SETTLE_S)
            for role, device in devices_by_role.items():
                path = directory / screenshot_file_name(role, device.name, theme, screen_label)
                path.write_bytes(capture_png(config, device))
                print(f"  {path.name}")
    finally:
        for role, mode in original_night_modes.items():
            if mode in RESTORABLE_NIGHT_MODES:
                set_night_mode(config, devices_by_role[role], mode)
    return directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wifi", action="store_true", help="adb over Wi-Fi (devices.json addresses)")
    add_device_selection_arguments(parser)
    parser.add_argument("--themes", default=f"{THEME_LIGHT},{THEME_DARK}", help=f"comma list from {KNOWN_THEMES}")
    parser.add_argument("--screen", help="label for the screen shown (start, join, host, settings, live, ...)")
    parser.add_argument("--label", default="screens", help="directory name suffix")
    parser.add_argument("--output-dir", type=Path, help=f"exact directory (default {DEFAULT_SCREENSHOT_ROOT}/<timestamp>_<label>)")
    arguments = parser.parse_args()
    config, devices_by_role = session_devices_from_arguments(arguments)
    directory = arguments.output_dir or timestamped_directory(DEFAULT_SCREENSHOT_ROOT, arguments.label)
    capture_screenshots_for_themes(config, devices_by_role, directory, parse_theme_list(arguments.themes), arguments.screen)
    print(f"screenshots in {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
