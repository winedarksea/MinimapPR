#!/usr/bin/env python3
"""Measure how a Reolink PTZ camera moves, before any aiming code relies on it.

Without ``--move`` it only reads: model, position, read delay, and whether the
camera's own tracking, patrol or return-to-guard is on.

With ``--move`` the camera turns through a full circle, to both tilt ends and
through its zoom range. Someone must be beside it, with the camera steady and
nothing in its way. Ctrl+C stops it. Every move has a time limit and a Stop in
``finally``, but killing this process or losing the network mid-move skips that
Stop; ``unattended_move`` below measures what the camera does then.

    python scripts/probe_reolink_ptz.py --host 192.168.1.34 --password-file camera_1.txt [--move]
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, AsyncIterator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minimappr.core.effectors.reolink_http import (  # noqa: E402
    PtzDirection,
    ReolinkCameraError,
    ReolinkHttpClient,
    ReolinkPosition,
)


@dataclass(frozen=True, slots=True)
class ProbeConfig:
    idle_reads: int = 8
    settle_poll_seconds: float = 0.15
    # Equal reads in a row that count as "stopped".
    settle_equal_reads: int = 3
    settle_limit_seconds: float = 6.0
    # Speeds are the camera's own 1-64 scale.
    burst_speeds: tuple[int, ...] = (1, 8, 20)
    burst_seconds: float = 0.6
    shortest_burst_seconds: float = 0.05
    shortest_burst_repeats: int = 3
    full_turn_speed: int = 20
    full_turn_limit_seconds: float = 90.0
    end_stop_speed: int = 20
    # Tilt ends are approached slowly: holding "up" at the top flips the camera
    # over, which pan then shows as a jump of half a turn.
    tilt_end_speed: int = 8
    tilt_end_equal_reads: int = 3
    flip_pan_counts: int = 100
    end_stop_limit_seconds: float = 45.0
    # Unchanged reads in a row, while commanded to move, that mean "at the end".
    end_stop_equal_reads: int = 5
    unattended_speed: int = 4
    unattended_seconds: float = 6.0
    region_speed: int = 20
    picture_width: int = 3840
    picture_height: int = 2160


class RealClock:
    def monotonic(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


@dataclass(frozen=True, slots=True)
class PositionSample:
    seconds: float
    position: ReolinkPosition


class ProbeAborted(RuntimeError):
    pass


def estimate_counts_per_turn(samples: list[tuple[float, int]]) -> float | None:
    """Pan counts in a full circle, from ``(seconds, pan)`` samples of a steady turn.

    The wrap falls between two reads, so the counts skipped there are filled in
    from the median turn rate. ``None`` if the turn never wrapped.
    """
    steps = [(b[0] - a[0], b[1] - a[1], a[1], b[1]) for a, b in zip(samples, samples[1:]) if b[0] > a[0]]
    moving = [step for step in steps if step[1] != 0]
    if len(moving) < 4:
        return None
    typical_step = statistics.median(abs(step[1]) for step in moving)
    wraps = [step for step in moving if abs(step[1]) > 5 * typical_step]
    if not wraps:
        return None
    rate = statistics.median(step[1] / step[0] for step in moving if step not in wraps)
    elapsed, jump, _, _ = wraps[0]
    return abs(rate * elapsed - jump)


class ReolinkMotionProbe:
    def __init__(self, client: ReolinkHttpClient, *, config: ProbeConfig, clock: Any) -> None:
        self._client = client
        self._config = config
        self._clock = clock

    # -- reading ---------------------------------------------------------

    async def _sample(self) -> PositionSample:
        """Stamped mid-request, the best guess for when the camera read its motors."""
        before = self._clock.monotonic()
        position = await self._client.position()
        return PositionSample((before + self._clock.monotonic()) / 2.0, position)

    async def measure_idle(self) -> dict[str, Any]:
        delays, positions = [], []
        for _ in range(self._config.idle_reads):
            before = self._clock.monotonic()
            positions.append(await self._client.position())
            delays.append(self._clock.monotonic() - before)
        return {
            "read_delay_seconds_median": round(statistics.median(delays), 3),
            "read_delay_seconds_max": round(max(delays), 3),
            "position": asdict(positions[-1]),
            "steady": len(set(positions)) == 1,
        }

    async def _settle(self) -> list[PositionSample]:
        samples = [await self._sample()]
        deadline = self._clock.monotonic() + self._config.settle_limit_seconds
        while self._clock.monotonic() < deadline:
            await self._clock.sleep(self._config.settle_poll_seconds)
            samples.append(await self._sample())
            tail = samples[-self._config.settle_equal_reads :]
            if len(tail) == self._config.settle_equal_reads and len({sample.position for sample in tail}) == 1:
                return samples
        raise ProbeAborted("the camera did not come to rest after Stop")

    # -- moving ----------------------------------------------------------

    @contextlib.asynccontextmanager
    async def _moving(self, direction: PtzDirection, speed: int) -> AsyncIterator[None]:
        try:
            await self._client.start_moving(direction, speed=speed)
            yield
        finally:
            # Shielded, so a Ctrl+C that cancels this task cannot cancel the Stop.
            await asyncio.shield(self._client.stop())

    async def _burst(self, direction: PtzDirection, speed: int, seconds: float) -> dict[str, Any]:
        start = (await self._sample()).position
        async with self._moving(direction, speed):
            await self._clock.sleep(seconds)
        stopped_at = self._clock.monotonic()
        settled = await self._settle()
        end = settled[-1].position
        still_moving = [s for s in settled if s.position != end]
        return {
            "direction": direction.value,
            "speed": speed,
            "seconds": seconds,
            "pan_change": end.pan_counts - start.pan_counts,
            "tilt_change": end.tilt_counts - start.tilt_counts,
            "pan_coast_after_stop": end.pan_counts - settled[0].position.pan_counts,
            "tilt_coast_after_stop": end.tilt_counts - settled[0].position.tilt_counts,
            "seconds_to_rest": round(max((s.seconds - stopped_at for s in still_moving), default=0.0), 2),
        }

    async def _run_to_end(self, direction: PtzDirection, speed: int, equal_reads: int) -> dict[str, Any]:
        """Move until the position stops changing."""
        start = (await self._sample()).position
        samples: list[PositionSample] = []
        async with self._moving(direction, speed):
            deadline = self._clock.monotonic() + self._config.end_stop_limit_seconds
            reached = False
            while not reached and self._clock.monotonic() < deadline:
                samples.append(await self._sample())
                tail = samples[-equal_reads:]
                reached = len(tail) == equal_reads and len({s.position for s in tail}) == 1
        rest = (await self._settle())[-1].position
        return {
            "direction": direction.value,
            "reached_end": reached,
            "position": asdict(samples[-1].position),
            "flipped_over": abs(rest.pan_counts - start.pan_counts) > self._config.flip_pan_counts,
        }

    async def measure_full_turn(self) -> dict[str, Any]:
        samples: list[tuple[float, int]] = []
        async with self._moving(PtzDirection.RIGHT, self._config.full_turn_speed):
            deadline = self._clock.monotonic() + self._config.full_turn_limit_seconds
            counts_per_turn = None
            while counts_per_turn is None and self._clock.monotonic() < deadline:
                sample = await self._sample()
                samples.append((sample.seconds, sample.position.pan_counts))
                counts_per_turn = estimate_counts_per_turn(samples)
                if len(samples) > 12 and len({pan for _, pan in samples[-12:]}) == 1:
                    break  # A pan end stop: this camera does not turn endlessly.
        await self._settle()
        pans = [pan for _, pan in samples]
        return {
            "counts_per_turn": round(counts_per_turn, 1) if counts_per_turn else None,
            "smallest_pan_seen": min(pans),
            "largest_pan_seen": max(pans),
            "seconds": round(samples[-1][0] - samples[0][0], 1),
        }

    async def measure_unattended_move(self) -> dict[str, Any]:
        """Does the camera keep turning when no further command arrives?"""
        samples = []
        async with self._moving(PtzDirection.LEFT, self._config.unattended_speed):
            started = self._clock.monotonic()
            while self._clock.monotonic() - started < self._config.unattended_seconds:
                samples.append(await self._sample())
        await self._settle()
        moving = [b.seconds - started for a, b in zip(samples, samples[1:]) if a.position != b.position]
        last_change = max(moving, default=0.0)
        return {
            "watched_seconds": self._config.unattended_seconds,
            "last_movement_seconds": round(last_change, 2),
            "stops_by_itself": last_change < self._config.unattended_seconds * 0.7,
        }

    async def measure_center_on_region(self) -> dict[str, Any]:
        """``Set3DPos`` on a full-size region a quarter picture to the right."""
        config = self._config
        start = (await self._sample()).position
        try:
            await self._client.center_on_picture_region(
                x=config.picture_width // 4,
                y=0,
                width=config.picture_width * 3 // 4,
                height=config.picture_height,
                picture_width=config.picture_width,
                picture_height=config.picture_height,
                speed=config.region_speed,
            )
            end = (await self._settle())[-1].position
        except ReolinkCameraError as exc:
            return {"accepted": False, "reason": str(exc)}
        finally:
            await asyncio.shield(self._client.stop())
        return {"accepted": True, "start": asdict(start), "end": asdict(end)}

    async def run(self) -> dict[str, Any]:
        config = self._config
        report: dict[str, Any] = {"full_turn": await self.measure_full_turn()}
        report["bursts"] = [
            await self._burst(direction, speed, config.burst_seconds)
            for speed in config.burst_speeds
            for direction in (PtzDirection.RIGHT, PtzDirection.LEFT, PtzDirection.UP, PtzDirection.DOWN)
        ]
        report["shortest_bursts"] = [
            await self._burst(direction, 1, config.shortest_burst_seconds)
            for direction in (PtzDirection.RIGHT, PtzDirection.UP)
            for _ in range(config.shortest_burst_repeats)
        ]
        report["unattended_move"] = await self.measure_unattended_move()
        report["tilt_ends"] = [
            await self._run_to_end(d, config.tilt_end_speed, config.tilt_end_equal_reads)
            for d in (PtzDirection.UP, PtzDirection.DOWN)
        ]
        report["zoom_ends"] = [
            await self._run_to_end(d, config.end_stop_speed, config.end_stop_equal_reads)
            for d in (PtzDirection.ZOOM_IN, PtzDirection.ZOOM_OUT)
        ]
        report["center_on_region"] = await self.measure_center_on_region()
        return report


async def _main(arguments: argparse.Namespace) -> int:
    client = ReolinkHttpClient(
        host=arguments.host,
        port=arguments.port,
        username=arguments.username,
        password=arguments.password_file.read_text(encoding="utf-8").strip(),
    )
    try:
        probe = ReolinkMotionProbe(client, config=ProbeConfig(), clock=RealClock())
        report: dict[str, Any] = {
            "model": (await client.device_info()).get("model"),
            "moves_itself": await client.self_movement_sources(),
            "idle": await probe.measure_idle(),
        }
        print(json.dumps(report, indent=2))
        if arguments.move:
            if report["moves_itself"]:
                raise ProbeAborted(f"turn these off on the camera first: {', '.join(report['moves_itself'])}")
            if not report["idle"]["steady"]:
                raise ProbeAborted("the camera is already moving")
            print("Moving now. Ctrl+C stops the camera.", flush=True)
            report["movement"] = await probe.run()
            print(json.dumps(report["movement"], indent=2))
        if arguments.output is not None:
            arguments.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return 0
    except (ReolinkCameraError, ProbeAborted) as exc:
        print(f"Probe stopped: {exc}", file=sys.stderr)
        return 1
    finally:
        await client.close()


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=80)
    parser.add_argument("--username", default="admin")
    parser.add_argument("--password-file", type=Path, required=True)
    parser.add_argument("--move", action="store_true", help="move the camera; someone must be beside it")
    parser.add_argument("--output", type=Path, help="also write the report to this JSON file")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(_main(_parse_arguments())))
    except KeyboardInterrupt:
        sys.exit(130)
