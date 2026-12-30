"""A phone placed by GNSS: how far its position may be trusted."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.calibration.phone_alignment.alignment_config import ClockSolveConfig
from minimappr.calibration.phone_alignment.phone_gnss_fixes import PhoneGnssFix
from minimappr.calibration.phone_alignment.session_description import PhoneSessionEntry, phone_placement_prior
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.models import GeoPoint

ACCURACY_M = 5.0


def _east_std_m(east_offsets_m: np.ndarray) -> float:
    frame = LocalCoordinateFrame(origin=GeoPoint(lat=45.0, lon=-93.0, alt_m=0.0), mode="flat")
    places = [frame.local_to_geo((float(east), 0.0, 0.0)) for east in east_offsets_m]
    fixes = [PhoneGnssFix(place.lat, place.lon, ACCURACY_M, None) for place in places]
    entry = PhoneSessionEntry(node_id="phone-a", run_directory=None)
    prior = phone_placement_prior(entry, fixes, frame, np.zeros((1, 3)), ClockSolveConfig())
    assert prior.source == "gnss"
    return float(prior.std_m[0])


def test_fixes_that_agree_keep_their_stated_accuracy() -> None:
    stated_m = ACCURACY_M / ClockSolveConfig().gnss_accuracy_radius_per_sigma
    assert _east_std_m(np.linspace(-1.0, 1.0, 40)) == pytest.approx(stated_m)


def test_fixes_spread_wider_than_their_accuracy_are_trusted_less() -> None:
    assert _east_std_m(np.linspace(0.0, 30.0, 40)) > 10.0
