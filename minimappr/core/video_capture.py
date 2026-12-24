"""Headless ffmpeg video capture subprocess manager.

Handles platform-specific hardware codec selection, process lifecycle, and
first-frame timestamp extraction so the post-processor can align audio exactly
to the first actual video frame (avoiding 50–500 ms driver init latency).

Platform codec priority:
    Linux / Pi   → h264_v4l2m2m (V4L2 M2M kernel encoder)
    macOS        → h264_videotoolbox (VideoToolbox)
    fallback     → libx264 -preset veryfast -crf 18
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import platform
import re
import shlex
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from minimappr.utils.platform_compatibility import FORCE_KILL_SIGNAL

logger = logging.getLogger(__name__)

# ── Platform codec detection ──────────────────────────────────────────────────

def _default_codec() -> list[str]:
    system = platform.system()
    if system == "Linux":
        return ["-c:v", "h264_v4l2m2m"]
    if system == "Darwin":
        return ["-c:v", "h264_videotoolbox"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]


def _libcamera_source_args() -> list[str]:
    """On Pi (Linux with libcamera), route through the libcamera-vid pipe."""
    if platform.system() == "Linux":
        return []  # populated by build_command when libcamera_mode=True
    return []


# showinfo prints one line per frame; checksum=0 skips per-frame plane hashing
# and mean/stdev, which would cost real CPU at 1080p on a Pi.
_SHOWINFO_FILTER = "showinfo=checksum=0"
_SHOWINFO_LOG_TAG = b"Parsed_showinfo"
# Frame 0's line, e.g. "[Parsed_showinfo_0 @ 0x..] n:   0 pts:      0 pts_time:0  duration: ..."
# `-progress` output never carries pts_time, so showinfo is the frame-accurate source.
_FIRST_FRAME_SHOWINFO_PATTERN = re.compile(
    rb"\bn:\s*0\s+pts:\s*-?\d+\s+pts_time:(-?\d+(?:\.\d*)?)"
)


# ffmpeg keeps only the last video filter flag, so a user filter in codec_args
# would silently replace showinfo; these are merged into one chain instead.
_VIDEO_FILTER_FLAGS = frozenset({"-vf", "-filter:v", "-filter"})


def _split_video_filters(codec_args: list[str]) -> tuple[str, list[str]]:
    """Return (filter chain ending in showinfo, codec_args without filter flags)."""
    user_filters: list[str] = []
    remaining_codec_args: list[str] = []
    arg_iter = iter(codec_args)
    for arg in arg_iter:
        if arg in _VIDEO_FILTER_FLAGS:
            filter_value = next(arg_iter, None)
            if filter_value is None:
                raise VideoCaptureError(f"codec_args flag {arg} has no filter value")
            user_filters.append(filter_value)
        else:
            remaining_codec_args.append(arg)
    return ",".join(user_filters + [_SHOWINFO_FILTER]), remaining_codec_args


def parse_first_frame_pts_time_seconds(stderr_line: bytes) -> float | None:
    """Return frame 0's ``pts_time`` (s) from a showinfo stderr line, else None."""
    match = _FIRST_FRAME_SHOWINFO_PATTERN.search(stderr_line)
    if match is None:
        return None
    return float(match.group(1))


# ── Public API ────────────────────────────────────────────────────────────────

@dataclass
class VideoCaptureConfig:
    output_path: Path
    """Where to write the raw (no audio) MP4."""
    width: int = 1920
    height: int = 1080
    fps: int = 30
    codec_args: list[str] = field(default_factory=_default_codec)
    """Override codec.  Defaults to platform-appropriate hardware encoder."""
    video_source: str | None = None
    """ffmpeg input source string.  None = autodetect."""
    libcamera_mode: bool = False
    """Use libcamera-vid | ffmpeg pipe on Raspberry Pi Bookworm."""
    first_frame_timeout_s: float = 5.0
    """How long start() waits for the first-frame showinfo line before
    anchoring to process-spawn time."""
    stderr_tail_line_count: int = 20
    """Non-showinfo stderr lines kept for failure diagnostics."""


@dataclass
class VideoCaptureResult:
    """Returned when capture stops successfully."""
    output_path: Path
    first_frame_pts_ns: int
    """Nanosecond host-clock timestamp of the first actual video frame."""
    process_start_ns: int
    """Wall-clock ns when the ffmpeg process was spawned (for diagnostics)."""


class VideoCaptureError(RuntimeError):
    pass


class VideoCapture:
    """Manages a single headless video capture session.

    Usage::

        cap = VideoCapture(config)
        await cap.start()
        # ... recording ...
        result = await cap.stop()
    """

    def __init__(self, config: VideoCaptureConfig) -> None:
        self._config = config
        self._process: Optional[asyncio.subprocess.Process] = None
        self._first_frame_pts_ns: Optional[int] = None
        self._process_start_ns: int = 0
        self._pts_event = asyncio.Event()
        self._reader_task: Optional[asyncio.Task[None]] = None
        self._stderr_tail: list[str] = []
        self._use_process_groups = os.name == "posix"
        # Windows terminate() is a hard kill that would lose the MP4 moov atom, so
        # ffmpeg is asked to finish with its interactive "q" instead.
        self._quit_over_stdin = os.name == "nt"

    async def start(self) -> None:
        """Spawn ffmpeg and wait until the first frame timestamp is available."""
        if self._process is not None:
            raise VideoCaptureError("capture already running")

        cmd = self._build_command()
        logger.info("starting video capture: %s", " ".join(cmd))

        self._process_start_ns = time.time_ns()
        subprocess_kwargs: dict[str, object] = {
            "stdout": asyncio.subprocess.DEVNULL,
            "stderr": asyncio.subprocess.PIPE,
        }
        if self._quit_over_stdin:
            subprocess_kwargs["stdin"] = asyncio.subprocess.PIPE
        if self._use_process_groups:
            # The libcamera path shells into a pipeline; isolating the session
            # lets stop() terminate the whole capture tree instead of only the
            # shell parent.
            subprocess_kwargs["start_new_session"] = True
        self._process = await asyncio.create_subprocess_exec(
            *cmd,
            **subprocess_kwargs,
        )
        self._reader_task = asyncio.create_task(
            self._parse_stderr(self._process),
            name="video_capture_stderr_reader",
        )

        # Wait for the first frame's showinfo line before returning.
        first_frame_timeout_s = self._config.first_frame_timeout_s
        try:
            await asyncio.wait_for(
                self._pts_event.wait(), timeout=first_frame_timeout_s
            )
        except asyncio.TimeoutError:
            if self._process.returncode is not None:
                raise VideoCaptureError(
                    "video capture exited before first frame: "
                    + _format_stderr_tail(self._stderr_tail)
                )
            logger.warning(
                "video capture: first-frame pts_time not received within %.1f s; "
                "using process-spawn time as fallback",
                first_frame_timeout_s,
            )
            self._first_frame_pts_ns = self._process_start_ns

    async def stop(self) -> VideoCaptureResult:
        """Ask ffmpeg to stop (SIGTERM; "q" on Windows) so it finalises the MP4 moov atom, and wait."""
        if self._process is None:
            raise VideoCaptureError("capture is not running")

        proc = self._process
        logger.info("stopping video capture")
        if self._quit_over_stdin and proc.stdin is not None:
            with contextlib.suppress(ConnectionError):  # already exited
                proc.stdin.write(b"q")
                await proc.stdin.drain()
        else:
            self._signal_capture_tree(proc, signal.SIGTERM)

        try:
            await asyncio.wait_for(proc.wait(), timeout=15.0)
        except asyncio.TimeoutError:
            logger.warning("ffmpeg did not exit when asked; killing it")
            self._signal_capture_tree(proc, FORCE_KILL_SIGNAL)
            await proc.wait()

        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                # Expected: we cancelled the reader task above. But if *this*
                # coroutine was the one cancelled, propagate rather than swallow.
                if not self._reader_task.cancelled():
                    raise
            except Exception as exc:  # noqa: BLE001 - reader teardown must not block shutdown
                logger.debug("video reader task raised during shutdown: %s", exc)
            self._reader_task = None

        self._process = None

        pts_ns = self._first_frame_pts_ns or self._process_start_ns
        return VideoCaptureResult(
            output_path=self._config.output_path,
            first_frame_pts_ns=pts_ns,
            process_start_ns=self._process_start_ns,
        )

    def _signal_capture_tree(
        self,
        proc: asyncio.subprocess.Process,
        sig: signal.Signals,
    ) -> None:
        if self._use_process_groups and proc.pid is not None:
            try:
                os.killpg(proc.pid, sig)
                return
            except ProcessLookupError:
                return
            except OSError as exc:
                logger.warning(
                    "video capture process-group signal failed; falling back to direct process signal: %s",
                    exc,
                )

        try:
            if sig == FORCE_KILL_SIGNAL:
                proc.kill()
            else:
                proc.terminate()
        except ProcessLookupError:
            pass

    # ── internal ──────────────────────────────────────────────────────────────

    def _build_command(self) -> list[str]:
        cfg = self._config
        video_filter_chain, codec_args = _split_video_filters(cfg.codec_args)

        if cfg.libcamera_mode and platform.system() == "Linux":
            # libcamera-vid | ffmpeg pipe pattern for Pi Bookworm.
            return [
                "bash", "-c",
                f"libcamera-vid -o - --codec h264 --width {cfg.width} "
                f"--height {cfg.height} --framerate {cfg.fps} -t 0 | "
                f"ffmpeg -f h264 -i pipe:0 -vf {shlex.quote(video_filter_chain)} "
                + " ".join(codec_args)
                + f" -y {cfg.output_path}",
            ]

        # Standard ffmpeg path.
        source = cfg.video_source or _autodetect_source()
        cmd = ["ffmpeg"]

        # Capture input options must precede the input they configure.
        cmd += _source_input_args(source, cfg)

        # showinfo logs each frame's pts_time to stderr for first-frame anchoring.
        cmd += ["-vf", video_filter_chain]

        # Codec.
        cmd += codec_args

        # Output (overwrite without prompt).
        cmd += ["-y", str(cfg.output_path)]

        return cmd

    async def _parse_stderr(self, proc: asyncio.subprocess.Process) -> None:
        """Read ffmpeg stderr; anchor frame 0's showinfo pts_time to wall clock."""
        assert proc.stderr is not None
        tail_line_count = self._config.stderr_tail_line_count

        while True:
            try:
                line = await proc.stderr.readline()
            except Exception:
                break
            if not line:
                break
            # Per-frame showinfo lines would flush real errors out of the tail.
            if _SHOWINFO_LOG_TAG not in line:
                decoded_line = line.decode("utf-8", errors="replace").strip()
                if decoded_line:
                    self._stderr_tail.append(decoded_line)
                    self._stderr_tail = self._stderr_tail[-tail_line_count:]

            if not self._pts_event.is_set():
                pts_s = parse_first_frame_pts_time_seconds(line)
                if pts_s is not None:
                    # showinfo logs frame 0 as it enters the filter graph, so
                    # parse time ~= its arrival; ffmpeg rebases input start_time
                    # so pts_s ~= 0.  Subtracting pts_s gives the wall clock of
                    # PTS=0, i.e. the MP4's time origin.  This corrects for
                    # camera init latency (50–500 ms) that makes
                    # process_start_ns an inaccurate video origin.
                    # process_start_ns + pts_s would anchor to spawn time, but
                    # the camera may not have delivered its first frame until
                    # well after spawn, introducing a constant AV drift.
                    self._first_frame_pts_ns = time.time_ns() - int(
                        pts_s * 1_000_000_000
                    )
                    self._pts_event.set()
                    logger.debug(
                        "video first frame pts_time=%.6f s → %d ns",
                        pts_s,
                        self._first_frame_pts_ns,
                    )


def _autodetect_source() -> str:
    system = platform.system()
    if system == "Darwin":
        # Return the device index, not the format name.  _source_input_args
        # already supplies "-f avfoundation", so the source string must be
        # the camera index (e.g. "0") that ffmpeg expects after "-i".
        return "0"
    if system == "Linux":
        return "/dev/video0"
    return "0"


def _source_input_args(source: str, cfg: VideoCaptureConfig) -> list[str]:
    system = platform.system()
    if system == "Darwin":
        return [
            "-f", "avfoundation",
            "-framerate", str(min(cfg.fps, 30)),
            "-video_size", "640x480",
            "-i", f"{source}:none",
        ]
    if system == "Linux":
        return [
            "-f", "v4l2",
            "-framerate", str(cfg.fps),
            "-video_size", f"{cfg.width}x{cfg.height}",
            "-i", source,
        ]
    return [
        "-f", "dshow",
        "-framerate", str(cfg.fps),
        "-video_size", f"{cfg.width}x{cfg.height}",
        "-i", f"video={source}",
    ]


def _format_stderr_tail(lines: list[str]) -> str:
    if not lines:
        return "ffmpeg produced no diagnostic output"
    return "\n".join(lines[-8:])
