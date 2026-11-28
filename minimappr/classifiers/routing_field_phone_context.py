"""The phone-only ``field_phone`` routing context (Field Mode).

Field Mode phones run this context on-device; ``minimappr-core``'s
``classifier_chain`` module mirrors the schema and these rules. The server
validates and serves the context but never executes it, which is what lets
phone thresholds (BirdNET 0.25) differ from the server's (0.40).

Two context fields exist only here: ``member_min_confidence`` (per-member
threshold replacing the member's ``min_confidence`` in this context) and
``disabled_members`` (run entries or chain ids kept configured but switched
off until the user enables them on the phone).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from minimappr.classifiers.routing import ChainSpec, ClassifierSpec, ContextSpec

CONTEXT_FIELD_PHONE = "field_phone"
# Backends a phone can run (each has a Field Mode classifier model id).
FIELD_PHONE_BACKENDS = {"birdnet", "yamnet", "drone_head"}
# Phones score short 3 s BirdNET+ V3 windows and the host's call matcher
# re-checks across phones, so they report below the server's 0.40.
FIELD_PHONE_BIRDNET_MIN_CONFIDENCE = 0.25


def validate_context_member_switches(
    context: ContextSpec,
    classifiers: dict[str, ClassifierSpec],
    chains: Sequence[ChainSpec],
    source: str,
) -> None:
    """Field-phone rules; server contexts reject the phone-only fields because
    the server factory would silently ignore them."""
    label = f"{source}: contexts[{context.name!r}]"
    if context.name != CONTEXT_FIELD_PHONE:
        if context.member_min_confidence or context.disabled_members:
            raise ValueError(
                f"{label}: member_min_confidence / disabled_members are only valid in "
                f"the {CONTEXT_FIELD_PHONE!r} context"
            )
        return
    if any(
        value is not None
        for value in (context.interval_seconds, context.window_seconds, context.min_rms)
    ):
        raise ValueError(
            f"{label}: interval_seconds / window_seconds / min_rms are server-only; "
            "the phone's Stage-1 trigger schedules its windows"
        )
    reachable_chains = [chain for chain in chains if chain.after in context.run]
    reachable_member_ids = set(context.run) | {chain.chain_id for chain in reachable_chains}
    for member_id in sorted(reachable_member_ids):
        backend = classifiers[member_id].backend
        if backend not in FIELD_PHONE_BACKENDS:
            raise ValueError(
                f"{label}: member {member_id!r} ({backend}) cannot run on a phone; "
                f"phone backends are {sorted(FIELD_PHONE_BACKENDS)}"
            )
    for field_name, member_ids in (
        ("member_min_confidence", context.member_min_confidence.keys()),
        ("disabled_members", context.disabled_members),
    ):
        for member_id in member_ids:
            if member_id not in reachable_member_ids:
                raise ValueError(
                    f"{label}.{field_name} references {member_id!r}, which is neither a run "
                    "member nor a chain after one"
                )


__all__ = [
    "CONTEXT_FIELD_PHONE",
    "FIELD_PHONE_BACKENDS",
    "FIELD_PHONE_BIRDNET_MIN_CONFIDENCE",
    "validate_context_member_switches",
]
