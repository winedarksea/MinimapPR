"""Which up/down half-space a node's coplanar-array solve uses.

A planar array's TDOAs are mirror-symmetric across its plane; a half-space
picks the side. A node may declare its own (``NodeSpec.half_space``); a
SIRITH_PLANAR node that doesn't (firmware packets never do) takes
``Settings.localization_planar_half_space``; every other node type has none.
The sidecar applies the same rule (``dsp_node_array_geometry_gate.rs``).
"""

from __future__ import annotations

from minimappr.models import NodeSpec, NodeType

DEFAULT_PLANAR_HALF_SPACE = "upper"
PLANAR_HALF_SPACE_VALUES = frozenset({"upper", "lower", "none"})


def resolve_node_half_space(spec: NodeSpec, planar_default: str) -> str:
    """``spec.half_space`` when declared, else the planar default or ``"none"``."""
    if spec.half_space is not None:
        return spec.half_space
    return planar_default if spec.node_type == NodeType.SIRITH_PLANAR else "none"
