"""A review form saves only over the review it was opened with; clients that do not say so still work."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from minimappr.main import app
from tests.test_http_api import _configure_env, _ingest_single_frame, _wait_for_detections


@pytest.fixture
def reviewed_call(monkeypatch, tmp_path: Path):
    """A client, the address of one call's review, and that call."""
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=3600)
    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        call = _wait_for_detections(client)[0]
        yield client, f"/api/v1/detections/{call['id']}/review", call


def _review(**changes) -> dict:
    return {"review_state": "confirmed", "review_label": "Veery", "review_label_category": "bird", **changes}


def test_an_outdated_form_is_refused_with_the_current_record(reviewed_call, tmp_path: Path) -> None:
    client, review_url, call = reviewed_call
    theirs = client.patch(review_url, json=_review(review_notes="theirs"))
    assert theirs.status_code == 200

    mine = _review(
        review_label="Song Sparrow", promote_to_training=True, expected_review_updated_ns=call["review_updated_ns"]
    )
    refused = client.patch(review_url, json=mine)
    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert detail["code"] == "review_changed_elsewhere"
    assert detail["detection"]["review_notes"] == "theirs"
    assert detail["detection"]["review_updated_ns"] == theirs.json()["review_updated_ns"]
    # Refused before anything was written.
    assert client.get(f"/api/v1/detections/{call['id']}").json()["review_label"] == "Veery"
    assert not (tmp_path / "training" / f"{call['id']}.wav").exists()
    assert "Song Sparrow" not in {row["name"] for row in client.get("/api/v1/labels").json()["labels"]}

    mine["expected_review_updated_ns"] = detail["detection"]["review_updated_ns"]
    assert client.patch(review_url, json=mine).status_code == 200


def test_repeating_a_save_whose_answer_was_lost_is_no_conflict(reviewed_call) -> None:
    client, review_url, _call = reviewed_call
    save = _review(review_notes=" mine ", expected_review_updated_ns=None)
    assert client.patch(review_url, json=save).status_code == 200
    repeated = client.patch(review_url, json=save)
    assert repeated.status_code == 200
    assert repeated.json()["review_notes"] == "mine"


def test_a_request_without_the_expected_review_is_never_a_conflict(reviewed_call) -> None:
    client, review_url, _call = reviewed_call
    assert client.patch(review_url, json=_review()).status_code == 200
    assert client.patch(review_url, json=_review(review_label="Song Sparrow")).status_code == 200
    # The expectation alone changes nothing.
    assert client.patch(review_url, json={"expected_review_updated_ns": 1}).status_code == 400


def test_each_save_gets_a_later_time_even_when_the_clock_steps_back(reviewed_call, monkeypatch) -> None:
    client, review_url, _call = reviewed_call
    first = client.patch(review_url, json=_review()).json()["review_updated_ns"]
    monkeypatch.setattr("minimappr.api.detection_review_conflict.time.time_ns", lambda: first - 10**9)
    assert client.patch(review_url, json=_review(review_notes="x")).json()["review_updated_ns"] > first


def test_of_two_simultaneous_forms_only_one_saves(reviewed_call) -> None:
    client, review_url, call = reviewed_call

    async def save_both() -> list[int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as both:
            answers = await asyncio.gather(*(
                both.patch(
                    review_url,
                    json=_review(review_label=label, expected_review_updated_ns=call["review_updated_ns"]),
                )
                for label in ("Veery", "Song Sparrow", "Blue Jay")
            ))
        return sorted(answer.status_code for answer in answers)

    assert client.portal.call(save_both) == [200, 409, 409]
