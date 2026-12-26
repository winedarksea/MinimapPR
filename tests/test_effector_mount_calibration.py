"""Mount geometry and fit, checked against hand-worked cases and known mounts."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from minimappr.core.effectors.ptz_calibration_record import CameraPictureSettings, PtzCalibration
from minimappr.core.effectors.ptz_mount_calibration import (
    CalibrationError,
    MountModel,
    MountSighting,
    direction_to,
    fit_mount,
    heading_from_pointing,
)

_CAMERA = (10.0, 20.0, 302.0)
# Around the camera, at different heights and distances of 2.5 to 6 m.
_OFFSETS = {0: (0.0, 3.0, -1.0), 1: (4.0, 1.0, 0.8), 2: (2.0, -3.0, -0.5), 3: (-1.0, -6.0, 1.5), 4: (-4.0, 0.5, 0.2)}
_UPRIGHT_PICTURE = CameraPictureSettings(flipped=True, mirrored=True)


def _point(offset) -> tuple[float, float, float]:
    return tuple(camera + part for camera, part in zip(_CAMERA, offset))


def _sightings(mount: MountModel, offsets, *, noise_deg: float = 0.0) -> list[MountSighting]:
    noise = random.Random(4)
    sightings = []
    for label, offset in offsets.items():
        pan, elevation = mount.pan_and_elevation(direction_to(_CAMERA, _point(offset))[0])
        sightings.append(
            MountSighting(
                str(label), pan + noise.gauss(0, noise_deg), elevation + noise.gauss(0, noise_deg), _point(offset)
            )
        )
    return sightings


def _largest_aim_error_deg(actual: MountModel, fitted: MountModel) -> float:
    return max(
        math.degrees(math.acos(min(1.0, float(actual.site_direction(p, e) @ fitted.site_direction(p, e)))))
        for p in range(0, 360, 20)
        for e in (-10, 0, 30)
    )


@pytest.mark.parametrize(
    ("mount", "pan", "elevation", "expected"),
    [
        (MountModel(0.0), 0.0, 0.0, (0, 1, 0)),
        (MountModel(0.0), 90.0, 0.0, (1, 0, 0)),  # Clockwise from north is east.
        (MountModel(90.0), 90.0, 0.0, (0, -1, 0)),
        (MountModel(30.0), 200.0, 90.0, (0, 0, 1)),
        (MountModel(0.0, tilt_offset_deg=30.0), 0.0, 60.0, (0, 0, 1)),
        # Hung from the ceiling: turning right looks west, and its "up" is down.
        (MountModel(0.0, upside_down=True), 0.0, 0.0, (0, 1, 0)),
        (MountModel(0.0, upside_down=True), 90.0, 0.0, (-1, 0, 0)),
        (MountModel(0.0, upside_down=True), 0.0, 90.0, (0, 0, -1)),
        # Leaning about east raises what lies north and leaves east where it was.
        (MountModel(0.0, lean_about_east_deg=90.0), 0.0, 0.0, (0, 0, 1)),
        (MountModel(0.0, lean_about_east_deg=90.0), 90.0, 0.0, (1, 0, 0)),
        (MountModel(0.0, lean_about_north_deg=90.0), 90.0, 0.0, (0, 0, -1)),
    ],
)
def test_directions_match_hand_worked_cases(mount, pan, elevation, expected) -> None:
    direction = mount.site_direction(pan, elevation)
    assert np.allclose(direction, expected, atol=1e-12)
    assert np.allclose(mount.site_direction(*mount.pan_and_elevation(direction)), direction)


@pytest.mark.parametrize("upside_down", [False, True])
def test_fit_recovers_a_leaning_mount(upside_down: bool) -> None:
    mount = MountModel(217.0, -3.0, 4.0, -6.0, upside_down=upside_down)
    fit = fit_mount(_sightings(mount, _OFFSETS, noise_deg=0.15), _CAMERA, upside_down=upside_down)
    assert (fit.method, fit.level_mount_reason) == ("full", None)
    assert _largest_aim_error_deg(mount, fit.mount) < 0.5
    assert 0.1 < fit.aim_uncertainty_deg < 1.0
    assert max(fit.error_deg_without_itself.values()) < 1.5


def test_one_point_gives_heading_and_tilt() -> None:
    mount = MountModel(300.0, 5.0)
    fit = fit_mount(_sightings(mount, {0: _OFFSETS[0]}), _CAMERA, upside_down=False)
    assert (fit.method, fit.level_mount_reason) == ("level_mount", "too_few_points")
    assert _largest_aim_error_deg(mount, fit.mount) < 0.01
    assert fit.error_deg_without_itself == {}, "one point cannot be checked"


def test_bunched_points_do_not_give_a_lean() -> None:
    offsets = {0: (0.0, 4.0, 0.0), 1: (0.4, 4.0, 0.3), 2: (-0.4, 4.0, -0.2)}
    fit = fit_mount(_sightings(MountModel(10.0), offsets, noise_deg=0.2), _CAMERA, upside_down=False)
    assert (fit.method, fit.level_mount_reason) == ("level_mount", "points_too_close_together")


def test_a_mismeasured_point_stands_out() -> None:
    sightings = _sightings(MountModel(80.0, 1.0, 2.0, 1.0), _OFFSETS, noise_deg=0.1)
    wrong = sightings[2]
    sightings[2] = MountSighting(wrong.label, wrong.pan_deg, wrong.elevation_deg, _point((2.0, -3.0, 0.1)))
    fit = fit_mount(sightings, _CAMERA, upside_down=False)
    errors = fit.error_deg_without_itself
    assert max(errors, key=errors.get) == "2"
    assert errors["2"] > 5.0


def test_pointing_ignores_the_height_of_the_point() -> None:
    for upside_down in (False, True):
        mount = MountModel(42.0, upside_down=upside_down)
        pan, _ = mount.pan_and_elevation(direction_to(_CAMERA, _point((3.0, 1.0, -2.0)))[0])
        found = heading_from_pointing(pan, _CAMERA, (13.0, 21.0, 0.0), upside_down=upside_down)
        assert found.heading_deg == pytest.approx(42.0)
    with pytest.raises(CalibrationError, match="point_too_close"):
        heading_from_pointing(0.0, _CAMERA, _CAMERA, upside_down=False)


def test_saved_calibration_survives_json_and_knows_when_it_is_outdated() -> None:
    saved = PtzCalibration(MountModel(12.0, 1.0, 2.0, 3.0), _CAMERA, 26, _UPRIGHT_PICTURE, 5, {"method": "full"})
    calibration = PtzCalibration.from_config(saved.to_config())
    assert calibration == saved
    assert calibration.outdated_by(position_m=_CAMERA, picture=_UPRIGHT_PICTURE) == []
    assert calibration.outdated_by(position_m=(10.0, 20.1, 302.0), picture=CameraPictureSettings(True, False)) == [
        "camera_position",
        "mirror",
    ]
    assert calibration.outdated_by(position_m=None, picture=None) == ["camera_position"]
    assert calibration.zoom_differs(200) and not calibration.zoom_differs(27)
    for unusable in (None, {}, {"mount": {}}, {**saved.to_config(), "camera_position_m": [1.0, math.nan, 2.0]}):
        assert PtzCalibration.from_config(unusable) is None
