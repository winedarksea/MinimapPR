"""Published source levels of the source-level ladder, and their conversion to
the simulator's level.

The chain from a figure to a signal-to-noise ratio:

1. ``minimappr-sim`` scales each clip so the RMS over its non-zero samples is
   the call's ``level_db_spl_at_1m`` (dB re 20 uPa, unweighted). A published
   figure of another kind (peak, short-window RMS, A-weighted Lmax) is turned
   into that with the clip's own crest factor (``sounding_rms_level_db_spl_at_1m``).
2. A figure at another distance is moved to 1 m by 1/r spreading only; air and
   ground losses inside the reference distance (at most 7.5 m here) are ignored.
3. The simulator applies 1/r, ISO 9613 absorption and echoes. A tetra's
   digital full scale (sample 1.0) is an instantaneous 20 Pa, the peak of
   120 dB SPL; it has no limiter, so louder samples clip at full scale.
4. Noise floor per microphone: 35 dB SPL ambient (low-passed at 800 Hz) plus
   30 dB SPL microphone self noise, about 36 dB SPL broadband (-84 dBFS).
5. The in-band SNR at each node is then measured on the rendered audio.

Where a source does not state something needed for the chain, the choice made
here is listed in ``assumed``; where no usable figure was found at all the
value itself is an assumption.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

# How a published figure measures level.
LEVEL_TYPE_PEAK = "peak"
# Loudest RMS over a stated window.
LEVEL_TYPE_WINDOW_RMS = "window_rms"
# Loudest exponentially time-weighted RMS (sound level meter "Fast": window_seconds is the time constant).
LEVEL_TYPE_TIME_WEIGHTED_MAX = "time_weighted_max"
# RMS over the sounding part: the simulator's own definition, no conversion.
LEVEL_TYPE_SOUNDING_RMS = "sounding_rms"

WEIGHTING_NONE = "unweighted"
WEIGHTING_A = "A"
FAST_TIME_CONSTANT_SECONDS = 0.125


@dataclass(frozen=True)
class PublishedSourceLevel:
    value_db_spl: float
    level_type: str
    reference_distance_m: float
    weighting: str
    citation: str
    url: str | None
    # What the citation does not state (or, for value_db_spl, does not give).
    assumed: tuple[str, ...] = ()
    note: str = ""
    window_seconds: float | None = None


# Statistical pass-by regression for free-flowing cars, L = a ln(v km/h) + b
# (the accelerating-car curve lies above it, as the report's text says).
CAR_PASS_BY_SPEED_KMH = 70.0
CAR_PASS_BY_LMAX_DBA = 13.257 * math.log(CAR_PASS_BY_SPEED_KMH) + 20.624

GUNSHOT_LEVEL = PublishedSourceLevel(
    value_db_spl=145.0,
    level_type=LEVEL_TYPE_WINDOW_RMS,
    window_seconds=0.009,
    reference_distance_m=3.0,
    weighting=WEIGHTING_NONE,
    citation=(
        "R. C. Maher and S. R. Shaw, 'Directional Aspects of Forensic Gunshot Recordings', AES 39th Int. Conf. "
        "(2010): 12 gauge shotgun (00 buck), muzzle blast RMS over 9 ms at 3 m, on axis, 'near 145 dB'"
    ),
    url="https://nios.montana.edu/rmaher/publications/maher_aesconf_0610_1-6.pdf",
    note="On axis is the loudest direction: the same paper gives 129 dB behind the shooter (16 dB less).",
)
HOWL_LEVEL = PublishedSourceLevel(
    value_db_spl=93.0,
    level_type=LEVEL_TYPE_SOUNDING_RMS,
    reference_distance_m=1.0,
    weighting=WEIGHTING_NONE,
    citation=(
        "P. M. Scheifele, D. G. Browning and L. M. Scheifele, 'Canine acoustics. II', ASA 133rd meeting (1997), "
        "abstract 4pAB6: 'the source level for a howling Eastern Coyote is a relatively high 93 dB'"
    ),
    url="https://auditory.org/asamtgs/asa97pen/4pAB/4pAB6.html",
    assumed=("level_type", "reference_distance_m", "weighting"),
    note="Conference abstract only; the measurement method is not described.",
)
VEHICLE_LEVEL = PublishedSourceLevel(
    value_db_spl=CAR_PASS_BY_LMAX_DBA,
    level_type=LEVEL_TYPE_TIME_WEIGHTED_MAX,
    window_seconds=FAST_TIME_CONSTANT_SECONDS,
    reference_distance_m=7.5,
    weighting=WEIGHTING_A,
    citation=(
        "H. Steven (RWTUEV), 'Investigations on Noise Emission of Motor Vehicles in Road Traffic', German "
        "Environment Agency project 200 54 135 (2005), Figure 6: cars, free-flowing, statistical pass-by at 7.5 m, "
        f"Lmax = 13.257 ln(v) + 20.624 dB(A), taken at {CAR_PASS_BY_SPEED_KMH:.0f} km/h"
    ),
    url="https://www.umweltbundesamt.de/system/files/medien/publikation/long/3092.pdf",
    assumed=("time_weighting_fast", "vehicle_spectrum"),
    note="One passenger car; lorries are louder. The unweighted level depends on the synthetic spectrum.",
)
JUNCO_LEVEL = PublishedSourceLevel(
    value_db_spl=92.0,
    level_type=LEVEL_TYPE_TIME_WEIGHTED_MAX,
    window_seconds=FAST_TIME_CONSTANT_SECONDS,
    reference_distance_m=1.0,
    weighting=WEIGHTING_NONE,
    citation=(
        "D. G. Reichard et al., Behaviour 150 (2013) 1183-1202: dark-eyed junco long-range song playback set to "
        "92 dB SPL at 1 m, 'comparable to the natural amplitude of junco LRS (Nolan et al., 2002)'"
    ),
    url="https://patricellilab.faculty.ucdavis.edu/wp-content/uploads/sites/147/2014/12/Reichard-et-al-2013.pdf",
    assumed=("level_type", "weighting"),
    note="Second hand: Nolan et al. (2002) was not read.",
)
CROW_LEVEL = PublishedSourceLevel(
    value_db_spl=90.0,
    level_type=LEVEL_TYPE_SOUNDING_RMS,
    reference_distance_m=1.0,
    weighting=WEIGHTING_NONE,
    citation=(
        "ASSUMPTION: no measured American crow source level was found. The value is the simulator fixtures' "
        "songbird level (SONGBIRD_LEVEL_DB_SPL_AT_1M)"
    ),
    url=None,
    assumed=("value_db_spl", "level_type", "reference_distance_m", "weighting"),
)


def sounding_rms(samples: np.ndarray) -> float:
    """RMS over non-zero samples: ``normalize_active_rms`` of the simulator."""
    active = samples[samples != 0.0].astype(np.float64)
    if active.size == 0:
        raise ValueError("source clip is silent")
    return float(np.sqrt(np.mean(active**2)))


def a_weighted(samples: np.ndarray, sample_rate_hz: int) -> np.ndarray:
    """IEC 61672 A-weighting (magnitude only: phase does not change an RMS level here)."""
    padded_length = 2 * samples.size
    frequency_squared = np.fft.rfftfreq(padded_length, 1.0 / sample_rate_hz) ** 2
    pole_1, pole_2, pole_3, pole_4 = (frequency**2 for frequency in (20.598997, 107.65265, 737.86223, 12194.217))
    response = (pole_4 * frequency_squared**2) / (
        (frequency_squared + pole_1)
        * np.sqrt((frequency_squared + pole_2) * (frequency_squared + pole_3))
        * (frequency_squared + pole_4)
    )
    # +2.00 dB makes the response 0 dB at 1 kHz.
    response *= 10.0 ** (2.0 / 20.0)
    return np.fft.irfft(np.fft.rfft(samples.astype(np.float64), padded_length) * response, padded_length)[: samples.size]


def _published_measure(samples: np.ndarray, sample_rate_hz: int, level: PublishedSourceLevel) -> float:
    """What the published figure's method reads on this clip, in the clip's own units."""
    weighted = a_weighted(samples, sample_rate_hz) if level.weighting == WEIGHTING_A else samples.astype(np.float64)
    if level.level_type == LEVEL_TYPE_PEAK:
        return float(np.max(np.abs(weighted)))
    if level.level_type == LEVEL_TYPE_SOUNDING_RMS:
        return sounding_rms(samples) if level.weighting == WEIGHTING_NONE else float(np.sqrt(np.mean(weighted**2)))
    if level.window_seconds is None:
        raise ValueError(f"level type {level.level_type!r} needs window_seconds")
    window_samples = max(1, int(round(level.window_seconds * sample_rate_hz)))
    if level.level_type == LEVEL_TYPE_WINDOW_RMS:
        energy = np.concatenate(([0.0], np.cumsum(weighted**2)))
        width = min(window_samples, weighted.size)
        return float(np.sqrt(np.max(energy[width:] - energy[:-width]) / window_samples))
    if level.level_type == LEVEL_TYPE_TIME_WEIGHTED_MAX:
        decay = math.exp(-1.0 / window_samples)
        return float(np.sqrt(np.max(lfilter([1.0 - decay], [1.0, -decay], weighted**2))))
    raise ValueError(f"unknown level type {level.level_type!r}")


def sounding_rms_level_db_spl_at_1m(level: PublishedSourceLevel, samples: np.ndarray, sample_rate_hz: int) -> float:
    """The simulator level that makes this clip read the published figure at its reference distance."""
    value_at_1m = level.value_db_spl + 20.0 * math.log10(level.reference_distance_m)
    crest_db = 20.0 * math.log10(_published_measure(samples, sample_rate_hz, level) / sounding_rms(samples))
    return value_at_1m - crest_db
