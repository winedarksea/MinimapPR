"""Recent solves that may be somebody talking whom no attributed track stands for.

A single array's far solve has a direction only and starts no track. A solve with a measured
position can also be on no track (held back, ambiguous), or on one nobody is shown (still hidden,
retracted). Speech attribution would then see an utterance with no talker and judge it at the node.
This picks the recent solves that could be its talker.

Anything unknown counts as a possible talker: a solve is left out only when this node did not hear
it, it was classified as something that cannot speak, or it belongs to an attributed track. A track
that merely lies in the same direction does not clear it: a second person may stand in front of or
behind the first.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from minimappr.core.recent_solve_memory import RecentSolve

UNTRACKED_DIRECTION_ID_PREFIX = "direction:"


def untracked_direction_id(solve: RecentSolve) -> str:
    return f"{UNTRACKED_DIRECTION_ID_PREFIX}{solve.solve_id}"


def untracked_talker_solves(
    solves: Iterable[RecentSolve],
    *,
    node_id: str,
    node_sensor_ids: Iterable[str],
    attributed_track_can_speak: Mapping[str, bool],
    speech_label_categories: frozenset[str],
    unknown_label_category: str,
) -> list[RecentSolve]:
    node_sensors = frozenset(node_sensor_ids)
    untracked = []
    for solve in solves:
        if not (solve.reporting_node_id == node_id or node_sensors & solve.sensor_ids):
            continue
        if solve.label_categories and not solve.label_categories & speech_label_categories:
            continue
        if solve.track_id in attributed_track_can_speak:
            named_as_talker = bool(solve.label_categories & (speech_label_categories - {unknown_label_category}))
            if attributed_track_can_speak[solve.track_id] or not named_as_talker:
                continue
        untracked.append(solve)
    return untracked
