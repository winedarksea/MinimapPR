"""First-frame PTS extraction for VideoCapture.

Fixture lines are real ffmpeg 9.0.2 stderr (lavfi testsrc through the same
``-vf showinfo=checksum=0`` flag the capture uses). The ``-progress`` block is
real output from the previous command line, which never carries ``pts_time``.
"""

from __future__ import annotations

import asyncio
import shlex
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from minimappr.core.video_capture import (
    VideoCapture,
    VideoCaptureConfig,
    parse_first_frame_pts_time_seconds,
)

SHOWINFO_STDERR_FIXTURE_PATH = (
    Path(__file__).parent / "fixtures" / "ffmpeg_showinfo_first_frame_stderr.txt"
)

REAL_PROGRESS_BLOCK_LINES = [
    b"frame=6",
    b"fps=0.00",
    b"stream_0_0_q=-1.0",
    b"bitrate= 284.2kbits/s",
    b"total_size=4737",
    b"out_time_us=133333",
    b"out_time_ms=133333",
    b"out_time=00:00:00.133333",
    b"dup_frames=0",
    b"drop_frames=0",
    b"speed=4.64x",
    b"progress=end",
]


def _showinfo_fixture_lines() -> list[bytes]:
    return [
        line.encode() + b"\n"
        for line in SHOWINFO_STDERR_FIXTURE_PATH.read_text().splitlines()
    ]


def test_parser_matches_only_frame_zero_showinfo_line():
    matches = [
        (line, parse_first_frame_pts_time_seconds(line))
        for line in _showinfo_fixture_lines()
    ]
    matched = [(line, pts) for line, pts in matches if pts is not None]
    assert len(matched) == 1
    assert b"n:   0 pts:" in matched[0][0]
    assert matched[0][1] == pytest.approx(0.0)


def test_parser_reads_nonzero_frame_zero_pts_time():
    line = (
        b"[Parsed_showinfo_0 @ 0x0] n:   0 pts:  15360 pts_time:0.5     "
        b"duration:    512 duration_time:0.0333333 fmt:yuv420p"
    )
    assert parse_first_frame_pts_time_seconds(line) == pytest.approx(0.5)


def test_parser_ignores_progress_output():
    assert all(
        parse_first_frame_pts_time_seconds(line) is None
        for line in REAL_PROGRESS_BLOCK_LINES
    )


class _FixtureStderrStream:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = list(lines)

    async def readline(self) -> bytes:
        return self._lines.pop(0) if self._lines else b""


class _FixtureProcess:
    def __init__(self, lines: list[bytes]) -> None:
        self.stderr = _FixtureStderrStream(lines)


def test_video_stderr_reader_anchors_first_frame_from_real_ffmpeg_output(tmp_path):
    capture = VideoCapture(VideoCaptureConfig(output_path=tmp_path / "out.mp4"))
    before_ns = time.time_ns()
    asyncio.run(capture._parse_stderr(_FixtureProcess(_showinfo_fixture_lines())))
    after_ns = time.time_ns()

    assert capture._pts_event.is_set()
    assert capture._first_frame_pts_ns is not None
    assert before_ns <= capture._first_frame_pts_ns <= after_ns
    # Per-frame showinfo spam must not displace real diagnostics in the tail.
    assert not any("Parsed_showinfo" in line for line in capture._stderr_tail)
    assert capture._stderr_tail[-1].startswith("[libx264")


def test_video_command_merges_user_filter_ahead_of_showinfo(tmp_path):
    capture = VideoCapture(
        VideoCaptureConfig(
            output_path=tmp_path / "out.mp4",
            video_source="0",
            codec_args=["-filter:v", "scale=640:-2", "-c:v", "libx264", "-vf", "hflip"],
        )
    )
    command = capture._build_command()
    filter_flag_positions = [
        index for index, arg in enumerate(command)
        if arg in {"-vf", "-filter:v", "-filter"}
    ]
    assert len(filter_flag_positions) == 1
    assert command[filter_flag_positions[0] + 1] == "scale=640:-2,hflip,showinfo=checksum=0"
    assert command[command.index("-c:v") + 1] == "libx264"


def test_video_libcamera_command_pipes_through_showinfo(tmp_path):
    capture = VideoCapture(
        VideoCaptureConfig(
            output_path=tmp_path / "out.mp4",
            libcamera_mode=True,
            codec_args=["-c:v", "h264_v4l2m2m", "-vf", "scale=1280:-2"],
        )
    )
    with patch("minimappr.core.video_capture.platform.system", return_value="Linux"):
        command = capture._build_command()
    assert command[:2] == ["bash", "-c"]
    pipeline = command[2]
    assert pipeline.startswith("libcamera-vid -o - --codec h264")
    ffmpeg_tokens = shlex.split(pipeline.split("|", 1)[1])
    assert ffmpeg_tokens.count("-vf") == 1
    assert ffmpeg_tokens[ffmpeg_tokens.index("-vf") + 1] == "scale=1280:-2,showinfo=checksum=0"
    assert "-progress" not in ffmpeg_tokens
    assert ffmpeg_tokens[-1] == str(tmp_path / "out.mp4")


def test_video_command_requests_showinfo_not_progress(tmp_path):
    capture = VideoCapture(
        VideoCaptureConfig(output_path=tmp_path / "out.mp4", video_source="0")
    )
    command = capture._build_command()
    assert command[command.index("-vf") + 1] == "showinfo=checksum=0"
    assert "-progress" not in command
