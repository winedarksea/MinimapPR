"""Site-origin rebind in the API-only role.

The API process owns no classifier or diagnostics runtime (those live in the
ingest worker). A rebind there must move the coordinate frame and origin
without touching classifier state, or the live DB poll loop dies every tick.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from minimappr import main
from minimappr.core.site_origin import SOURCE_MANUAL, SOURCE_PERSISTED, SiteOriginResolution, persist_site_origin
from minimappr.main import app
from minimappr.models import GeoPoint
from minimappr.storage.db import Storage
from tests.site_geometry_fixtures import SITE_ORIGIN


def _configure_api_role_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, db_path: Path) -> None:
    monkeypatch.setenv("MINIMAPPR_PROCESS_ROLE", "api")
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "python")
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(db_path))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(tmp_path / "snippets"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MINIMAPPR_FEDERATION_ENABLED", "false")


@pytest.fixture
def classifier_build_calls(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    calls: list[object] = []

    def recording_build_runtime_classifier(settings):
        calls.append(settings)
        raise AssertionError("API role must not build a runtime classifier")

    monkeypatch.setattr(main, "_build_runtime_classifier", recording_build_runtime_classifier)
    return calls


def test_api_role_rebind_moves_origin_without_building_classifier(
    monkeypatch, tmp_path: Path, classifier_build_calls
) -> None:
    _configure_api_role_env(monkeypatch, tmp_path, tmp_path / "api-rebind.db")
    new_origin = GeoPoint(lat=SITE_ORIGIN.lat + 0.01, lon=SITE_ORIGIN.lon, alt_m=SITE_ORIGIN.alt_m)
    with TestClient(app) as client:
        assert not hasattr(app.state, "classifier")
        assert not hasattr(app.state, "diagnostics")
        client.portal.call(
            main._rebind_site_origin,
            app,
            SiteOriginResolution(origin=new_origin, source=SOURCE_MANUAL),
        )
        assert app.state.coordinate_frame.origin == new_origin
        assert app.state.registry._coordinate_frame.origin == new_origin
        assert app.state.settings.site_origin_lat == new_origin.lat
        assert app.state.site_origin_resolution_source == SOURCE_MANUAL
    assert classifier_build_calls == []


@pytest.mark.parametrize("process_role", ["combined", "ingest"])
def test_classifier_owning_roles_rebuild_classifier_and_diagnostics_on_rebind(
    monkeypatch, tmp_path: Path, process_role: str
) -> None:
    # Inverse of the API-role guard: roles that own the DSP runtime must still
    # rebuild the classifier and hand it to diagnostics on an origin change.
    _configure_api_role_env(monkeypatch, tmp_path, tmp_path / f"{process_role}-rebind.db")
    monkeypatch.setenv("MINIMAPPR_PROCESS_ROLE", process_role)
    built_classifiers: list[SimpleNamespace] = []

    def fake_build_runtime_classifier(settings):
        classifier = SimpleNamespace(settings=settings, close=lambda: None)
        built_classifiers.append(classifier)
        return classifier

    monkeypatch.setattr(main, "_build_runtime_classifier", fake_build_runtime_classifier)
    new_origin = GeoPoint(lat=SITE_ORIGIN.lat + 0.01, lon=SITE_ORIGIN.lon, alt_m=SITE_ORIGIN.alt_m)
    with TestClient(app) as client:
        diagnostics_swaps: list[object] = []
        monkeypatch.setattr(
            app.state.diagnostics,
            "replace_classifier",
            lambda classifier: diagnostics_swaps.append(classifier),
        )
        # The lifespan builds the startup classifier; only the rebind's build counts.
        startup_classifier_count = len(built_classifiers)
        client.portal.call(
            main._rebind_site_origin,
            app,
            SiteOriginResolution(origin=new_origin, source=SOURCE_MANUAL),
        )
        assert len(built_classifiers) == startup_classifier_count + 1
        assert app.state.classifier is built_classifiers[-1]
        assert app.state.coordinate_frame.origin == new_origin
    assert diagnostics_swaps == [built_classifiers[-1]]


def test_api_role_live_poll_adopts_persisted_origin_without_building_classifier(
    monkeypatch, tmp_path: Path, classifier_build_calls
) -> None:
    # Regression: _api_live_db_poll_loop calls _sync_site_origin_from_storage
    # first; an AttributeError there aborted every tick's detection/track/
    # environment hydration.
    db_path = tmp_path / "api-origin.db"
    persisted_origin = GeoPoint(lat=SITE_ORIGIN.lat - 0.02, lon=SITE_ORIGIN.lon, alt_m=SITE_ORIGIN.alt_m)

    async def seed_persisted_origin() -> None:
        storage = Storage(db_path)
        await storage.initialize()
        try:
            await persist_site_origin(
                storage,
                SiteOriginResolution(origin=persisted_origin, source=SOURCE_PERSISTED),
            )
        finally:
            await storage.close()

    asyncio.run(seed_persisted_origin())
    _configure_api_role_env(monkeypatch, tmp_path, db_path)
    with TestClient(app) as client:
        client.portal.call(main._sync_site_origin_from_storage, app)
        assert app.state.coordinate_frame.origin == persisted_origin
        assert app.state.settings.site_origin_lat == persisted_origin.lat
        assert app.state.site_origin_resolution_source == SOURCE_PERSISTED
    assert classifier_build_calls == []
