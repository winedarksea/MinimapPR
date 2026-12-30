"""The solve production runs, for the measuring scripts: the dispatcher of ``build_localizer_from_settings``.

Imports nothing from the product at module level, so the quick check's worker can load it
against whichever revision's ``minimappr`` is on its path.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace

import numpy as np

ALGORITHM_CHOICES = ("gcc_phat", "srp_phat", "music", "esprit")
ALGORITHM_HELP = (
    "force this solver (strategy 'fixed'); default: the production strategy, which picks by geometry. "
    "A solver the dispatcher cannot run still falls back to gcc_phat, and three microphones always use it, "
    "as in production"
)


def production_settings(algorithm: str | None):
    from minimappr.config import Settings

    settings = Settings()
    if algorithm is None:
        return settings
    # Without strategy 'fixed' the dispatcher ignores the configured algorithm.
    return replace(settings, localization_strategy="fixed", localization_algorithm=algorithm)


def production_dispatcher(algorithm: str | None = None):
    from minimappr.core.localization_dispatch import build_localizer_from_settings

    dispatcher = build_localizer_from_settings(production_settings(algorithm))
    if algorithm is not None and algorithm not in dispatcher.algorithms:
        raise SystemExit(f"this build has no solver {algorithm!r}: {sorted(dispatcher.algorithms)}")
    return dispatcher


def set_band_policy(dispatcher, **changes) -> None:
    """Every solver behind the dispatcher gets the changed pair band or taper."""
    for localizer in dispatcher.algorithms.values():
        localizer.band_policy = replace(localizer.band_policy, **changes)


@contextmanager
def patched_everywhere(owner_module: str, name: str, make_replacement: Callable) -> Iterator[None]:
    """Replace a product function in every loaded ``minimappr`` module that holds it.

    Modules import these functions by name, so patching the owner alone misses their copies,
    and which modules hold one differs between revisions.
    """
    import importlib

    original = getattr(importlib.import_module(owner_module), name)
    replacement = make_replacement(original)
    holders = [
        module for key, module in list(sys.modules.items())
        if key.startswith("minimappr") and getattr(module, name, None) is original
    ]
    for module in holders:
        setattr(module, name, replacement)
    try:
        yield
    finally:
        for module in holders:
            setattr(module, name, original)


def solve_call(dispatcher, call: dict):
    """One call (``scene_call``) through the dispatcher; three sensors take the planar solve, as in fusion."""
    arguments = {key: call[key] for key in (
        "sensor_positions", "sensor_windows", "sample_rate_hz", "temperature_c", "humidity_fraction",
        "sensor_timing_uncertainty_seconds", "sensor_node_ids", "node_position_std_m",
    )}
    if len(call["sensor_positions"]) == 3:
        return dispatcher.localize_2d(**arguments, fixed_z_m=call["fixed_z_m"])
    return dispatcher.localize(**arguments)


def plain_result(result) -> dict:
    from minimappr.core.localization import LocalizationError

    # A NaN error would make every comparison false and so hide a loss; it is a lost call.
    if not np.all(np.isfinite(result.position_m)):
        raise LocalizationError(f"solver {result.resolved_algorithm!r} returned a non-finite position")
    covariance = result.position_covariance_m2
    return {
        "position_m": [float(axis) for axis in result.position_m],
        "covariance_m2": None if covariance is None else np.asarray(covariance, dtype=float).tolist(),
        "mode": result.range_projection_mode,
        "solver": result.resolved_algorithm,
    }


def scene_call(scene, *, sample_rate_hz: int, temperature_c: float, humidity_fraction: float) -> dict:
    """What fusion hands the solver for one ``PairWeightScene``, as plain picklable data."""
    stated_m = scene.node_position_std_m
    return {
        "sensor_positions": scene.sensor_positions,
        "sensor_windows": scene.sensor_windows,
        "sample_rate_hz": sample_rate_hz,
        "temperature_c": temperature_c,
        "humidity_fraction": humidity_fraction,
        "sensor_timing_uncertainty_seconds": scene.sensor_clock_std_s,
        "sensor_node_ids": scene.sensor_node_ids,
        "node_position_std_m": dict.fromkeys(scene.sensor_positions, stated_m) if stated_m > 0.0 else None,
        "fixed_z_m": float(scene.source_m[2]),
    }
