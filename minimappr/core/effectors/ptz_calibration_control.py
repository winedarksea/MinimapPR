"""Calibration actions for ``EffectorManager``: survey tags, fit, save, clear."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import asdict, replace
from typing import Any, Awaitable, Callable

from minimappr.core.effectors.april_tag_survey import TagSighting, TagSurveyResult, survey_tags_in_view
from minimappr.core.effectors.base import EffectorDriverError, ExecutionResult
from minimappr.core.effectors.ptz_calibration_record import CALIBRATION_CONFIG_KEY, PtzCalibration
from minimappr.core.effectors.ptz_mount_calibration import (
    CalibrationError,
    MountFit,
    MountFitConfig,
    MountSighting,
    fit_mount,
    heading_from_pointing,
)
from minimappr.core.effectors.calibration_check import check_against_tags
from minimappr.core.effectors.follow_endings import CALIBRATION
from minimappr.core.effectors.ptz_movement import MovementOwner
from minimappr.core.effectors.ptz_movement_permit import MovementPermit
from minimappr.core.effectors.ptz_runtime import PtzRuntime
from minimappr.core.effectors.tag_layout_fit import TagLayoutFit, TagToTagDistance, TapedTag, fit_tag_layout
from minimappr.models import Vec3

logger = logging.getLogger(__name__)


def _failed(error: EffectorDriverError) -> ExecutionResult:
    return ExecutionResult(status="REJECTED", failure_class=error.reason)


class PtzCalibrationControlMixin:
    """Uses the manager's runtimes, movement control and storage."""

    def calibration_state(self, node_id: str) -> dict[str, Any] | None:
        """The calibration in use and the tags recorded so far, for the settings page."""
        runtime = self._runtimes.get(node_id)
        if runtime is None:
            return None
        driver = runtime.driver
        calibration = getattr(driver, "calibration", None)
        return {
            "supported": hasattr(driver, "survey_angles"),
            "camera_position_m": runtime.spec.position_m,
            "calibration": calibration.to_config() if calibration is not None else None,
            "outdated_by": driver.calibration_outdated_by() if calibration is not None else [],
            "checked_since_connect": getattr(driver, "count_checked_since_connect", False),
            "recorded_tag_ids": sorted(runtime.tag_sightings),
            # As seen, before any lens correction, so a fit can be repeated from them.
            "sightings": [asdict(sighting) for _, sighting in sorted(runtime.tag_sightings.items())],
        }

    async def survey_tags(self, node_id: str, *, permit: MovementPermit | None = None) -> ExecutionResult:
        """Center and record every tag in the current picture. Moves the camera."""
        runtime = self._runtimes.get(node_id)
        rejection = self._manual_rejection(runtime, "survey_angles")
        if rejection is not None:
            return rejection
        driver = runtime.driver
        found: list[TagSurveyResult] = []
        count_epoch = driver.count_epoch

        async def _survey() -> ExecutionResult:
            found.append(await survey_tags_in_view(driver))
            return ExecutionResult(status="COMPLETED")

        result = await self._run_calibration_move(runtime, _survey, permit)
        if runtime.tag_sightings_count_epoch is not driver.count_epoch:
            # The motor count shifted, or a power cut may have shifted it.
            runtime.tag_sightings.clear()
            runtime.tag_sightings_count_epoch = driver.count_epoch
        if found and driver.count_epoch is not count_epoch:
            # Some of these were seen before the shift, some after.
            return ExecutionResult(status="FAILED", failure_class="position_jumped")
        if found:
            runtime.tag_sightings.update({sighting.tag.tag_id: sighting for sighting in found[0].sightings})
            missed = found[0].missed_tag_ids
            if missed:
                result.detail = "tags_missed:" + ",".join(str(tag_id) for tag_id in missed)
        return result

    async def _run_calibration_move(
        self,
        runtime: PtzRuntime,
        move: Callable[[], Awaitable[ExecutionResult]],
        permit: MovementPermit | None,
    ) -> ExecutionResult:
        result = await self._movements.run(
            runtime.movement,
            MovementOwner.CALIBRATION,
            move,
            on_started=lambda: self._movement_started(runtime),
            refusal=self._permit_check_of_person(runtime, permit, MovementOwner.CALIBRATION, CALIBRATION),
        )
        self._refresh_status_in_background(runtime)
        return result

    async def check_calibration(self, node_id: str, *, permit: MovementPermit | None = None) -> ExecutionResult:
        """Look at a tag of the calibration: is it where the motor count says? Moves the camera."""
        runtime = self._runtimes.get(node_id)
        rejection = self._manual_rejection(runtime, "survey_angles")
        if rejection is not None:
            return rejection
        driver = runtime.driver
        if driver.calibration is None:
            return ExecutionResult(status="REJECTED", failure_class="not_calibrated")
        changed = [reason for reason in driver.calibration_outdated_by() if reason != "motor_count"]
        if changed:
            # The tags would look misplaced, and the motor count would get the blame.
            return ExecutionResult(status="REJECTED", failure_class=f"calibration_outdated:{changed[0]}")
        result = await self._run_calibration_move(
            runtime, lambda: check_against_tags(driver, driver.calibration), permit
        )
        await self._remember_motor_count_state(runtime)
        return result

    async def _remember_motor_count_state(self, runtime: PtzRuntime) -> None:
        """Save whether the count shifted, for the next connection and the next start."""
        calibration = getattr(runtime.driver, "calibration", None)
        if calibration is None or calibration.motor_count_shifted == runtime.driver.motor_count_shifted:
            return
        await self._store_calibration(
            runtime.spec.id, replace(calibration, motor_count_shifted=runtime.driver.motor_count_shifted)
        )

    async def calibrate_from_pointing(
        self, node_id: str, point_m: Vec3, *, permit: MovementPermit | None = None
    ) -> ExecutionResult:
        """The camera now looks at ``point_m``: set the heading, taking the mount as level."""

        async def _fit(runtime: PtzRuntime) -> PtzCalibration:
            driver = runtime.driver
            last_move = runtime.movement.task
            position = await driver.position()
            if runtime.movement.task is not last_move:
                # It began to turn while it was asked, so this is not where the person saw it point.
                raise CalibrationError("camera_not_at_rest")
            pan_deg, _ = driver.survey_angles(position, 0.5, 0.5)
            picture = driver.picture_settings()
            mount = heading_from_pointing(
                pan_deg, runtime.spec.position_m, point_m, upside_down=picture.camera_is_upside_down
            )
            return PtzCalibration(
                mount=mount,
                camera_position_m=runtime.spec.position_m,
                zoom_counts=position.zoom_counts,
                picture=picture,
                created_ns=time.time_ns(),
                report={"method": "pointed_at"},
            )

        return await self._calibrate(node_id, _fit, permit)

    async def calibrate_from_tags(
        self,
        node_id: str,
        tag_positions_m: dict[int, Vec3],
        *,
        relative_to_camera: bool,
        permit: MovementPermit | None = None,
    ) -> ExecutionResult:
        """Fit the recorded sightings of these tags to their measured positions and save the result."""

        async def _fit(runtime: PtzRuntime) -> PtzCalibration:
            return await self._fit_tags(runtime, tag_positions_m, relative_to_camera)

        return await self._calibrate(node_id, _fit, permit)

    async def calibrate_from_tape(
        self,
        node_id: str,
        tags: list[TapedTag],
        tag_to_tag: list[TagToTagDistance],
        *,
        permit: MovementPermit | None = None,
    ) -> ExecutionResult:
        """Fit the recorded sightings together with tape distances, heights and compass bearings."""

        async def _fit(runtime: PtzRuntime) -> PtzCalibration:
            driver = runtime.driver
            _require_same_count(runtime)
            picture = driver.picture_settings()
            sightings = {tag.tag_id: runtime.tag_sightings[tag.tag_id] for tag in tags if tag.tag_id in runtime.tag_sightings}
            # Off the event loop: it takes long enough to delay live audio.
            layout = await asyncio.to_thread(
                fit_tag_layout,
                tags,
                tag_to_tag,
                {tag_id: driver.survey_angles(seen.position, seen.tag.x, seen.tag.y) for tag_id, seen in sightings.items()},
                upside_down=picture.camera_is_upside_down,
            )
            report = _layout_report(layout)
            _refuse_bad_fit(runtime, layout.mount, report)
            if layout.contradicted_tag_id is not None:
                logger.warning("camera %s calibration refused: %s", runtime.spec.id, report)
                raise CalibrationError(f"measurements_disagree:{layout.contradicted_tag_id}")
            return self._tag_calibration(runtime, layout.mount, list(sightings.values()), report)

        return await self._calibrate(node_id, _fit, permit)

    async def _fit_tags(
        self, runtime: PtzRuntime, tag_positions_m: dict[int, Vec3], relative_to_camera: bool
    ) -> PtzCalibration:
        driver, camera_m = runtime.driver, runtime.spec.position_m
        _require_same_count(runtime)
        unrecorded = sorted(set(tag_positions_m) - set(runtime.tag_sightings))
        if unrecorded:
            raise CalibrationError("tags_not_recorded:" + ",".join(map(str, unrecorded)))
        sightings = []
        for tag_id, point_m in tag_positions_m.items():
            seen = runtime.tag_sightings[tag_id]
            pan_deg, elevation_deg = driver.survey_angles(seen.position, seen.tag.x, seen.tag.y)
            if relative_to_camera:
                point_m = tuple(camera + offset for camera, offset in zip(camera_m, point_m))
            sightings.append(MountSighting(str(tag_id), pan_deg, elevation_deg, point_m))
        picture = driver.picture_settings()
        recorded = [runtime.tag_sightings[tag_id] for tag_id in tag_positions_m]
        fit = await asyncio.to_thread(fit_mount, sightings, camera_m, upside_down=picture.camera_is_upside_down)
        report = _report(fit, tag_positions_m, relative_to_camera)
        _refuse_bad_fit(runtime, fit, report)
        return self._tag_calibration(runtime, fit, recorded, report)

    @staticmethod
    def _tag_calibration(
        runtime: PtzRuntime, fit: MountFit, sightings: list[TagSighting], report: dict[str, Any]
    ) -> PtzCalibration:
        # Again, because the count can have shifted during the fit.
        _require_same_count(runtime)
        zooms = [sighting.position.zoom_counts for sighting in sightings]
        calibration = PtzCalibration(
            mount=fit.mount,
            camera_position_m=runtime.spec.position_m,
            zoom_counts=zooms[0],
            picture=runtime.driver.picture_settings(),
            created_ns=time.time_ns(),
            report=report,
        )
        if any(calibration.zoom_differs(zoom) for zoom in zooms):
            raise CalibrationError("zoom_changed_between_tags")
        return calibration

    async def clear_calibration(self, node_id: str) -> ExecutionResult:
        runtime = self._runtimes.get(node_id)
        if runtime is None:
            return ExecutionResult(status="FAILED", failure_class="not_found")
        self._permit_check_of_person(runtime, None, MovementOwner.CALIBRATION, CALIBRATION)
        runtime.tag_sightings.clear()
        return await self._save_calibration(node_id, None)

    async def _calibrate(
        self,
        node_id: str,
        fit: Callable[[PtzRuntime], Awaitable[PtzCalibration]],
        permit: MovementPermit | None,
    ) -> ExecutionResult:
        runtime = self._runtimes.get(node_id)
        if runtime is None or runtime.driver is None:
            return ExecutionResult(status="FAILED", failure_class="not_found")
        if runtime.slewing:
            # Before it takes the camera: whoever turns it goes on.
            return ExecutionResult(status="REJECTED", failure_class="camera_not_at_rest")
        # The fit reads where the camera points, so nothing older may turn it meanwhile.
        refusal = self._permit_check_of_person(runtime, permit, MovementOwner.CALIBRATION, CALIBRATION)()
        if refusal is not None:
            return ExecutionResult(status="REJECTED", failure_class=refusal)
        if not hasattr(runtime.driver, "survey_angles"):
            return ExecutionResult(status="REJECTED", failure_class="calibration_unsupported")
        if runtime.spec.position_m is None:
            return ExecutionResult(status="REJECTED", failure_class="camera_position_unknown")
        try:
            calibration = await fit(runtime)
        except EffectorDriverError as exc:
            # Also a camera that does not answer when asked where it points.
            return _failed(exc)
        return await self._save_calibration(node_id, calibration)

    async def _save_calibration(self, node_id: str, calibration: PtzCalibration | None) -> ExecutionResult:
        if not await self._store_calibration(node_id, calibration):
            return ExecutionResult(status="FAILED", failure_class="not_found")
        if calibration is not None:
            self._runtimes[node_id].driver.motor_count_confirmed()
        return ExecutionResult(status="COMPLETED")

    async def _store_calibration(self, node_id: str, calibration: PtzCalibration | None) -> bool:
        node = await self._storage.get_node_by_id(node_id)
        if node is None:
            return False
        capability_config = dict(node.get("capability_config") or {})
        capability_config.pop(CALIBRATION_CONFIG_KEY, None)
        if calibration is not None:
            capability_config[CALIBRATION_CONFIG_KEY] = calibration.to_config()
        await self._storage.update_node_operator_fields(node_id, capability_config=capability_config)
        await self.refresh_node({**node, "capability_config": capability_config})
        return True


def _require_same_count(runtime: PtzRuntime) -> None:
    if runtime.tag_sightings and runtime.tag_sightings_count_epoch is not runtime.driver.count_epoch:
        raise CalibrationError("position_jumped")


def _refuse_bad_fit(runtime: PtzRuntime, fit: MountFit, report: dict[str, Any]) -> None:
    refusal = fit.refusal(MountFitConfig())
    if refusal is not None:
        logger.warning("camera %s calibration refused: %s", runtime.spec.id, report)
        raise CalibrationError(refusal)


def _layout_report(layout: TagLayoutFit) -> dict[str, Any]:
    offsets = {int(label): layout.tag_offsets_m[int(label)] for label in layout.mount.error_deg_by_label}
    return {
        **_report(layout.mount, offsets, relative_to_camera=True),
        "heading_sigma_deg": round(layout.heading_sigma_deg, 2),
        "doubtful_measurements": layout.doubtful,
        "misfit_sigmas": {name: round(sigmas, 1) for name, sigmas in layout.misfit_sigmas.items()},
    }


def _report(fit: MountFit, tag_positions_m: dict[int, Vec3], relative_to_camera: bool) -> dict[str, Any]:
    return {
        "method": fit.method,
        "level_mount_reason": fit.level_mount_reason,
        "aim_uncertainty_deg": round(fit.aim_uncertainty_deg, 2),
        "rms_error_deg": round(fit.rms_error_deg, 2),
        # As entered, so the settings page can show them again.
        "relative_to_camera": relative_to_camera,
        "tags": [
            {
                "tag_id": int(label),
                "position_m": tag_positions_m[int(label)],
                "error_deg": round(error, 2),
                "error_deg_without_itself": (
                    round(fit.error_deg_without_itself[label], 2) if label in fit.error_deg_without_itself else None
                ),
            }
            for label, error in sorted(fit.error_deg_by_label.items(), key=lambda entry: int(entry[0]))
        ],
    }
