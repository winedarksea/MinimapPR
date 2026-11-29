"""Offline per-source extraction and object rendering for recordings.

Contracts live in :mod:`minimappr.object_render.types` (C1). Implementations
arrive in later packages: R4 (LCMV extractor + microphone-domain residual),
R5 (listener-frame trajectories), R11 (nearest-node selection + alignment).
Convention: AmbiX (ACN/SN3D), listener frame +X front, +Y left, +Z up.
"""
