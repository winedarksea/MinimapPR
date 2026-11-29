"""The ``continuous_clip`` routing context (use-case plan 3E: fast drone label).

While a continuous source keeps the continuous-source cadence open, both
ingest paths cut a short clip (the family policy's ``classifier_clip_seconds``,
2 s by default) at a rate limit and classify it here instead of waiting for
the 28 s survey render. The shipped default runs YAMNet only, so the drone
head rides its embedding frames through the existing ``drone_head`` chain;
BirdNET stays out (a 2 s clip is under one BirdNET segment and the survey
render still labels birds).

The clip's audio and timing come from the cadence, not from this context, so
the server-only scheduling fields (``interval_seconds`` / ``window_seconds`` /
``min_rms``) are rejected here: a value would be silently ignored.

``DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT`` is the shipped drone-head
short-clip rule (``drone_head.py``): a 2 s clip has 4 YAMNet frames, and two
winning frames are required instead of the one a 0.2 fraction allows. Long
clips are unaffected (the fraction asks for more frames there). Measured on
``drone_dataset`` by ``minimappr/sim/drone_head_short_clip_benchmark.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from minimappr.classifiers.routing import ContextSpec

CONTEXT_CONTINUOUS_CLIP = "continuous_clip"
# YAMNet carries the drone head (embedding chain); BirdNET is left to the survey.
CONTINUOUS_CLIP_DEFAULT_RUN: tuple[str, ...] = ("yamnet",)
DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT = 2


def validate_continuous_clip_context(context: ContextSpec, source: str) -> None:
    if context.name != CONTEXT_CONTINUOUS_CLIP:
        return
    if any(value is not None for value in (context.interval_seconds, context.window_seconds, context.min_rms)):
        raise ValueError(
            f"{source}: contexts[{context.name!r}]: interval_seconds / window_seconds / min_rms do not "
            "apply; the continuous-source cadence schedules and sizes its clips"
        )
