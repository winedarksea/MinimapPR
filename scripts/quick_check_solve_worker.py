"""Solves the quick check's scene files with whichever ``minimappr`` is on PYTHONPATH.

Run as a file, never imported: it must see one build's product code and nothing of the
checkout's. ``--broken`` damages this run on purpose, to check that the check notices.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import pickle
import zlib
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

# Every solve runs in a pool of processes; BLAS threads inside them cost many times the CPU they
# save. Set before NumPy is imported, which is when the libraries read it.
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np  # noqa: E402
from solver_route import patched_everywhere, plain_result, production_dispatcher, solve_call  # noqa: E402

BROKEN_VARIANTS = ("swapped channels", "turned node", "no position term", "wrong peak")
# Not broken: extra noise this far under each window, to compare two runs that differ only by chance.
JITTER_PREFIX = "jitter "
JITTER_BELOW_SIGNAL_DB = 30.0
# Lags this close to the chosen peak, in samples, belong to it.
PEAK_GUARD_SAMPLES = 1.5

_dispatcher = None
_broken: str | None = None


def _second_peak_lag_s(signal, reference, sample_rate_hz: int, max_tau_s: float, interp: int, chosen_s: float) -> float:
    """The best PHAT lag inside the search window that is not the chosen peak."""
    length = len(signal) + len(reference)
    cross = np.fft.rfft(signal, n=length) * np.conj(np.fft.rfft(reference, n=length))
    correlation = np.fft.irfft(cross / np.maximum(np.abs(cross), 1e-12), n=length * interp)
    most = max(1, int(max_tau_s * sample_rate_hz * interp))
    lags = np.arange(-most, most + 1)
    lags_s = lags / (sample_rate_hz * interp)
    elsewhere = np.abs(lags_s - chosen_s) > PEAK_GUARD_SAMPLES / sample_rate_hz
    if not elsewhere.any():
        return -chosen_s
    return float(lags_s[elsewhere][np.argmax(correlation[lags][elsewhere])])


def _wrong_peak(gcc_phat):
    def always_wrong(**arguments):
        lag_s, quality = gcc_phat(**arguments)
        wrong_s = _second_peak_lag_s(
            arguments["signal"], arguments["reference_signal"], arguments["sample_rate_hz"],
            arguments["max_tau_s"], arguments.get("interp", 1), lag_s,
        )
        return wrong_s, quality

    return always_wrong


def _swapped_channels(call: dict) -> dict:
    """Two channels of the first node change places; a node with one channel trades with the next node."""
    sensor_ids = sorted(call["sensor_positions"])
    first, second = sensor_ids[0], sensor_ids[1]
    windows = dict(call["sensor_windows"])
    windows[first], windows[second] = windows[second], windows[first]
    return {**call, "sensor_windows": windows}


def _turned_node(call: dict) -> dict:
    """The solver believes the first node stands 90 degrees further round. A one-channel node has nothing to turn."""
    node = min(call["sensor_node_ids"].values())
    members = [sensor_id for sensor_id, node_id in call["sensor_node_ids"].items() if node_id == node]
    centre_m = np.mean([call["sensor_positions"][sensor_id] for sensor_id in members], axis=0)
    turn = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    positions = dict(call["sensor_positions"])
    for sensor_id in members:
        positions[sensor_id] = (positions[sensor_id] - centre_m) @ turn + centre_m
    return {**call, "sensor_positions": positions}


def _jittered(call: dict, name: str) -> dict:
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    share = 10.0 ** (-JITTER_BELOW_SIGNAL_DB / 20.0)
    windows = {
        sensor_id: (window + share * np.sqrt(np.mean(window**2)) * rng.standard_normal(window.size)).astype(window.dtype)
        for sensor_id, window in call["sensor_windows"].items()
    }
    return {**call, "sensor_windows": windows}


def _start(tree: str, algorithm: str | None, broken: str | None) -> None:
    global _dispatcher, _broken
    import minimappr

    if not Path(minimappr.__file__).resolve().is_relative_to(Path(tree).resolve()):
        raise SystemExit(f"meant to solve with {tree}, but minimappr comes from {minimappr.__file__}")
    logging.disable(logging.WARNING)
    _dispatcher, _broken = production_dispatcher(algorithm), broken


def _solve(path: Path) -> tuple[str, dict]:
    from minimappr.core.localization import LocalizationError

    call = pickle.loads(path.read_bytes())
    patch = nullcontext()
    if _broken == "swapped channels":
        call = _swapped_channels(call)
    elif _broken == "turned node":
        call = _turned_node(call)
    elif _broken == "no position term":
        call = {**call, "node_position_std_m": None}
    elif _broken == "wrong peak":
        patch = patched_everywhere("minimappr.core.localization", "gcc_phat", _wrong_peak)
    elif _broken is not None:
        call = _jittered(call, _broken + path.name)
    with patch:
        try:
            return path.name, plain_result(solve_call(_dispatcher, call))
        except LocalizationError as error:
            return path.name, {"error": str(error)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--algorithm")
    parser.add_argument("--broken")
    parser.add_argument("--workers", type=int, required=True)
    arguments = parser.parse_args()
    if arguments.broken and not (arguments.broken in BROKEN_VARIANTS or arguments.broken.startswith(JITTER_PREFIX)):
        parser.error(f"unknown broken variant {arguments.broken!r}")
    paths = sorted(arguments.scenes.glob("*.pkl"))
    with ProcessPoolExecutor(
        arguments.workers, mp_context=multiprocessing.get_context("fork"),
        initializer=_start, initargs=(arguments.tree, arguments.algorithm, arguments.broken),
    ) as pool:
        results = dict(pool.map(_solve, paths, chunksize=1))
    arguments.out.write_bytes(pickle.dumps(results))


if __name__ == "__main__":
    main()
