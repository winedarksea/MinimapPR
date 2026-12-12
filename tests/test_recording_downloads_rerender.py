"""Re-render route (R12): calls the registered seam, 409 without raw audio, 503 without a handler."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

from fastapi.testclient import TestClient

from minimappr.core.capture_session import CaptureState
from minimappr.object_render.types import (
    RecordingRenderRequest,
    RecordingRenderResult,
    RenderedArtifact,
    RenderStatus,
)
from minimappr.recording_render import rerender_seam
from minimappr.recording_render.rerender_seam import (
    register_recording_rerender_handler,
    rerender_handler_from_renderer,
)
from tests.recording_export_test_support import (
    build_fake_rendered_session,
    build_recording_test_app,
    read_capture_session_row,
    seed_capture_sessions,
)

HANDLER_WAIT_SECONDS = 10.0


class _RecordingHandler:
    def __init__(self, *, fail: bool = False) -> None:
        self.requests: list[RecordingRenderRequest] = []
        self.finished = threading.Event()
        self._fail = fail

    async def __call__(self, request: RecordingRenderRequest) -> RecordingRenderResult:
        self.requests.append(request)
        try:
            if self._fail:
                raise RuntimeError("extractor diverged")
            return RecordingRenderResult(
                session_id=request.session_id,
                render_backend=request.render_backend,
                object_count=4,
                artifacts=tuple(
                    RenderedArtifact(name, RenderStatus.COMPLETED, request.work_dir / name)
                    for name in request.export_formats
                ),
                manifest_path=request.work_dir / "manifest.json",
            )
        finally:
            self.finished.set()


def _app_with_handler(session, handler):
    seed_capture_sessions(session.db_path, session.record)
    app = build_recording_test_app(session.db_path)
    register_recording_rerender_handler(handler, app_state=app.state)
    return app


def _wait_for_job(client: TestClient, handler: _RecordingHandler) -> None:
    assert handler.finished.wait(HANDLER_WAIT_SECONDS)
    for _ in range(200):
        if not client.get("/api/v1/recordings/rec-1/render-status").json()["rerender_in_progress"]:
            return
        threading.Event().wait(0.01)
    raise AssertionError("re-render job did not finish")


def test_rerender_calls_seam_with_request_from_raw_store(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    handler = _RecordingHandler()
    with TestClient(_app_with_handler(session, handler)) as client:
        response = client.post("/api/v1/recordings/rec-1/rerender", json={"formats": ["adm", "iamf"]})
        assert response.status_code == 202, response.text
        assert response.json()["render_status"]["adm"] == "pending"
        assert response.json()["node_ids"] == ["node-a"]
        _wait_for_job(client, handler)
        status = client.get("/api/v1/recordings/rec-1/render-status").json()
    (request,) = handler.requests
    assert request.is_rerender and request.export_formats == ("adm", "iamf")
    assert request.raw_store_path == session.raw_store_path
    assert request.listener_node_id == "node-a" and request.node_ids == ("node-a",)
    assert request.start_time_ns == session.record.start_time_ns
    assert request.work_dir.parent == session.record.work_dir
    assert status["render_status"]["adm"] == "completed" and status["object_count"] == 4
    row = read_capture_session_row(session.db_path, "rec-1")
    assert row["manifest_path"].endswith("manifest.json")


def test_rerender_defaults_to_enabled_formats_without_raw(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    handler = _RecordingHandler()
    with TestClient(_app_with_handler(session, handler)) as client:
        response = client.post("/api/v1/recordings/rec-1/rerender")
        assert response.status_code == 202
        _wait_for_job(client, handler)
    assert handler.requests[0].export_formats == ("adm", "ambix", "iamf", "stems", "trajectories")


def test_rerender_failure_marks_formats_failed(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    handler = _RecordingHandler(fail=True)
    with TestClient(_app_with_handler(session, handler)) as client:
        assert client.post("/api/v1/recordings/rec-1/rerender", json={"formats": ["stems"]}).status_code == 202
        _wait_for_job(client, handler)
        status = client.get("/api/v1/recordings/rec-1/render-status").json()
    assert status["render_status"]["stems"] == "failed"
    assert status["render_status"]["adm"] == "completed"
    assert "extractor diverged" in status["render_errors"]["pipeline"]


def test_rerender_409_when_raw_store_missing(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    session.record.raw_store_path = None
    handler = _RecordingHandler()
    with TestClient(_app_with_handler(session, handler)) as client:
        response = client.post("/api/v1/recordings/rec-1/rerender")
    assert response.status_code == 409 and "raw store missing" in response.json()["detail"]
    assert handler.requests == []


def test_rerender_409_when_raw_store_has_no_manifest(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    (session.raw_store_path / "manifest.json").unlink()
    with TestClient(_app_with_handler(session, _RecordingHandler())) as client:
        response = client.post("/api/v1/recordings/rec-1/rerender")
    assert response.status_code == 409 and "unreadable" in response.json()["detail"]


def test_rerender_409_when_raw_store_lacks_the_listener_node(tmp_path: Path) -> None:
    # The store's only node is not the session's listener: refuse rather than render it as the listener.
    session = build_fake_rendered_session(tmp_path)
    session.record.stream_key = "node-elsewhere"
    handler = _RecordingHandler()
    with TestClient(_app_with_handler(session, handler)) as client:
        response = client.post("/api/v1/recordings/rec-1/rerender")
    assert response.status_code == 409 and "node-elsewhere" in response.json()["detail"]
    assert handler.requests == []


def test_rerender_409_while_recording(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    session.record.state = CaptureState.RECORDING
    with TestClient(_app_with_handler(session, _RecordingHandler())) as client:
        response = client.post("/api/v1/recordings/rec-1/rerender")
    assert response.status_code == 409


def test_rerender_rejects_raw_and_unknown_formats(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    with TestClient(_app_with_handler(session, _RecordingHandler())) as client:
        raw = client.post("/api/v1/recordings/rec-1/rerender", json={"formats": ["raw"]})
        unknown = client.post("/api/v1/recordings/rec-1/rerender", json={"formats": ["mp3"]})
        missing = client.post("/api/v1/recordings/nope/rerender")
    assert raw.status_code == 422 and unknown.status_code == 422
    assert missing.status_code == 404


def test_rerender_503_without_registered_handler(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    assert rerender_seam.resolve_recording_rerender_handler(object()) is None
    with TestClient(_app_with_handler(session, None)) as client:
        response = client.post("/api/v1/recordings/rec-1/rerender")
    assert response.status_code == 503


def test_module_registry_and_renderer_adapter(tmp_path: Path) -> None:
    class _BlockingRenderer:
        render_backend = "python"

        def __init__(self) -> None:
            self.thread_names: list[str] = []

        def render(self, request: RecordingRenderRequest) -> RecordingRenderResult:
            self.thread_names.append(threading.current_thread().name)
            return RecordingRenderResult(request.session_id, "python", 0, (), None)

    renderer = _BlockingRenderer()
    handler = rerender_handler_from_renderer(renderer)
    register_recording_rerender_handler(handler)
    try:
        assert rerender_seam.resolve_recording_rerender_handler(object()) is handler
        session = build_fake_rendered_session(tmp_path)
        request = RecordingRenderRequest(
            session_id="rec-1", listener_node_id="node-a", node_ids=("node-a",), start_time_ns=0, end_time_ns=1,
            raw_store_path=session.raw_store_path, work_dir=tmp_path, export_formats=("adm",),
            render_backend="python", config=None, is_rerender=True,  # type: ignore[arg-type]
        )
        result = asyncio.run(handler(request))
    finally:
        register_recording_rerender_handler(None)
    assert result.session_id == "rec-1"
    assert renderer.thread_names and renderer.thread_names[0] != threading.main_thread().name


class _BlockingHandler(_RecordingHandler):
    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    async def __call__(self, request: RecordingRenderRequest) -> RecordingRenderResult:
        await asyncio.to_thread(self.release.wait, HANDLER_WAIT_SECONDS)
        return await super().__call__(request)


def test_delete_during_rerender_is_refused_so_the_row_is_not_resurrected(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    handler = _BlockingHandler()
    with TestClient(_app_with_handler(session, handler)) as client:
        assert client.post("/api/v1/recordings/rec-1/rerender", json={"formats": ["adm"]}).status_code == 202
        response = client.delete("/api/v1/recordings/rec-1")
        assert response.status_code == 409, response.text
        handler.release.set()
        _wait_for_job(client, handler)
    # Refused, not half-done: the row is intact for the finished re-render.
    assert read_capture_session_row(session.db_path, "rec-1") is not None
