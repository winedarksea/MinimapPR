"""Pure pass/fail checks shared by the session e2e scripts (no adb).

Inputs are the parsed dumpsys JSON (``SYNC_STATUS`` dicts) and pull records
from session_picture_pulls.py, keyed by session_device_roles role names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

from session_device_roles import ROLE_HOST
from session_picture_parsing import parse_session_picture

# Round ids start at 0 and the last round may still be in flight at the
# final poll, so the newest solved round may trail the count by two.
MAXIMUM_DIAGNOSTICS_LAG_ROUNDS = 2


def peer_rows(status: dict) -> list[dict]:
    """Rows carrying a range. Which row holds it depends on which phone the
    round solver picked as clock reference, so look at every row."""
    return [peer for peer in status.get("peers", []) if peer.get("range_m") is not None]


def joiner_statuses(statuses_by_role: dict[str, dict]) -> dict[str, dict]:
    return {role: status for role, status in statuses_by_role.items() if role != ROLE_HOST}


def roles_not_joined(statuses_by_role: dict[str, dict]) -> list[str]:
    return sorted(role for role, status in joiner_statuses(statuses_by_role).items() if not status.get("joined"))


def roles_not_sealed(statuses_by_role: dict[str, dict]) -> list[str]:
    """Sealed means SYNC_STATUS ``transport_unsealed`` is explicitly false; a
    missing key is not evidence of a sealed link."""
    return sorted(role for role, status in statuses_by_role.items() if status.get("transport_unsealed") is not False)


@dataclass
class CheckOutcome:
    lines: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)


def evaluate_live_ranges(
    host_status: dict,
    joiner_count: int,
    tape_distance_m: float | None,
    tolerance_m: float,
    tape_distance_by_pair_m: dict[frozenset[int], float] | None = None,
) -> CheckOutcome:
    """One joiner: the historic check on the host's peer range. Two or more:
    every pair of the N+1 phones must appear in ``ranged_pairs`` and each
    side must match the tape (the bench is an equilateral triangle, so one
    tape distance covers every side).

    ``tape_distance_by_pair_m`` keys are the two ``node_id``s of a pair, as
    ``ranged_pairs`` reports them (order-independent frozensets). When given,
    each ranged pair is scored against its own tape distance; a pair with no
    entry uses ``tape_distance_m`` if that is given, else it is reported as
    unscored (not a failure)."""
    if tape_distance_by_pair_m is not None:
        return _evaluate_ranged_pairs_against_own_tape_distances(
            host_status, joiner_count, tape_distance_m, tolerance_m, tape_distance_by_pair_m,
        )
    if tape_distance_m is None:
        raise ValueError("need tape_distance_m or tape_distance_by_pair_m")
    outcome = CheckOutcome()
    if joiner_count <= 1:
        rows = peer_rows(host_status)
        if not rows:
            outcome.failures.append("no live range to the joiner")
            return outcome
        _check_distance(outcome, "host-joiner", rows[0]["range_m"], tape_distance_m, tolerance_m)
        return outcome
    phone_count = joiner_count + 1
    expected_pair_count = len(list(combinations(range(phone_count), 2)))
    pairs = live_ranged_pairs(host_status)
    if len(pairs) < expected_pair_count:
        outcome.failures.append(f"only {len(pairs)} of {expected_pair_count} phone pairs ranged: {pairs}")
    for pair in pairs:
        _check_distance(outcome, f"{pair.get('first_node_id')}-{pair.get('second_node_id')}", pair["distance_m"], tape_distance_m, tolerance_m)
    return outcome


def live_ranged_pairs(host_status: dict) -> list[dict]:
    return [pair for pair in host_status.get("ranged_pairs", []) if pair.get("distance_m") is not None]


def _evaluate_ranged_pairs_against_own_tape_distances(
    host_status: dict,
    joiner_count: int,
    fallback_tape_distance_m: float | None,
    tolerance_m: float,
    tape_distance_by_pair_m: dict[frozenset[int], float],
) -> CheckOutcome:
    """Same pair-count gate as the single-distance path. A mapped pair must
    actually be ranged, otherwise its tape distance is silently never tested."""
    if any(len(pair_key) != 2 for pair_key in tape_distance_by_pair_m):
        raise ValueError(f"pair tape distances need exactly two node ids per key: {list(tape_distance_by_pair_m)}")
    outcome = CheckOutcome()
    phone_count = joiner_count + 1
    expected_pair_count = len(list(combinations(range(phone_count), 2)))
    pairs = live_ranged_pairs(host_status)
    if len(pairs) < expected_pair_count:
        outcome.failures.append(f"only {len(pairs)} of {expected_pair_count} phone pairs ranged: {pairs}")
    ranged_pair_keys = {frozenset((pair["first_node_id"], pair["second_node_id"])) for pair in pairs}
    for pair_key in tape_distance_by_pair_m:
        if pair_key not in ranged_pair_keys:
            outcome.failures.append(f"pair {'-'.join(str(node_id) for node_id in sorted(pair_key))} has a tape distance but no live range")
    for pair in pairs:
        pair_key = frozenset((pair["first_node_id"], pair["second_node_id"]))
        label = f"{pair['first_node_id']}-{pair['second_node_id']}"
        if pair_key in tape_distance_by_pair_m:
            _check_distance(outcome, label, pair["distance_m"], tape_distance_by_pair_m[pair_key], tolerance_m)
        elif fallback_tape_distance_m is not None:
            _check_distance(outcome, label, pair["distance_m"], fallback_tape_distance_m, tolerance_m)
        else:
            outcome.lines.append(f"range {label} {pair['distance_m']:.4f} m unscored: no tape distance for this pair")
    return outcome


def node_pair_tape_distances(
    pair_tape_distances: list[tuple[str, str, float]],
    node_id_by_device_name: dict[str, int],
) -> tuple[dict[frozenset[int], float], list[str]]:
    """Turns ``(device, device, metres)`` CLI rows into node-id keys. A device
    that never reported a node_id in the session cannot be keyed, so it is a
    failure instead of a silently unscored pair."""
    distance_by_pair: dict[frozenset[int], float] = {}
    failures: list[str] = []
    for first_name, second_name, metres in pair_tape_distances:
        missing = [name for name in (first_name, second_name) if name not in node_id_by_device_name]
        if missing:
            failures.append(f"no node_id seen for {missing}; cannot score pair {first_name}-{second_name}")
            continue
        distance_by_pair[frozenset((node_id_by_device_name[first_name], node_id_by_device_name[second_name]))] = metres
    return distance_by_pair, failures


def _check_distance(outcome: CheckOutcome, label: str, measured_m: float, tape_distance_m: float, tolerance_m: float) -> None:
    error = measured_m - tape_distance_m
    outcome.lines.append(f"range {label} {measured_m:.4f} m vs tape {tape_distance_m:.3f} m: error {error:+.4f} m")
    if abs(error) > tolerance_m:
        outcome.failures.append(f"range {label} error {error:+.3f} m exceeds ±{tolerance_m} m")


def stale_diagnostics_failure(host_status: dict) -> str | None:
    rounds = host_status.get("rounds_completed", 0)
    freshest_round = max((row.get("last_round_id", -1) for row in host_status.get("peers", [])), default=-1)
    if rounds and freshest_round < rounds - MAXIMUM_DIAGNOSTICS_LAG_ROUNDS:
        return f"peer diagnostics are stale: last solved round {freshest_round} of {rounds} completed (rounds finish without an island solve)"
    return None


def pictures_with_wrong_node_count(pull_records: list[dict], expected_node_count: int, not_before_mac_s: float | None = None) -> list[dict]:
    """Every SESSION_PICTURE pulled at or after ``not_before_mac_s`` must list
    exactly ``expected_node_count`` nodes; returns one row per offender."""
    offenders = []
    for record in pull_records:
        if record.get("session_picture") is None:
            continue
        if not_before_mac_s is not None and (record.get("mac_before_s") is None or record["mac_before_s"] < not_before_mac_s):
            continue
        picture = parse_session_picture(record["session_picture"], record.get("sync_status"))
        if len(picture.nodes) != expected_node_count:
            offenders.append({"role": record.get("role"), "mac_before_s": record.get("mac_before_s"), "node_count": len(picture.nodes),
                              "node_ids": [node.node_id for node in picture.nodes]})
    return offenders


def roles_without_pictures(pull_records: list[dict], roles: list[str], not_before_mac_s: float | None = None) -> list[str]:
    """Roles that produced no SESSION_PICTURE in the window: "every picture
    has N nodes" is vacuous for a phone that never printed one."""
    seen = {
        record.get("role") for record in pull_records
        if record.get("session_picture") is not None
        and (not_before_mac_s is None or (record.get("mac_before_s") or 0.0) >= not_before_mac_s)
    }
    return sorted(role for role in roles if role not in seen)
