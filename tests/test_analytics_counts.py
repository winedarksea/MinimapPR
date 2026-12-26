"""What the Analysis pages count: bases, all-label totals and the exact calls behind each number."""

from __future__ import annotations

import pytest

from tests.analytics_route_test_helpers import all_pages, analysis_client, answer_of, ids_of, store_call

BASES = ("corrected", "model", "confirmed")
COUNTING_ROUTES = ("daily", "labels", "labels/American Robin", "heatmap", "detections")


@pytest.fixture
async def served(monkeypatch, tmp_path):
    async with analysis_client(monkeypatch, tmp_path) as client_and_storage:
        yield client_and_storage


async def store_reviewed_calls(storage) -> None:
    robin, sparrow, jay = "American Robin", "Song Sparrow", "Blue Jay"
    await store_call(storage, robin, minutes_ago=5)
    await store_call(storage, robin, minutes_ago=65, review=("confirmed", None))
    await store_call(storage, robin, minutes_ago=70, review=("confirmed", sparrow))
    await store_call(storage, robin, minutes_ago=130, review=("rejected", None))
    await store_call(storage, robin, minutes_ago=135, review=("unreviewed", jay))  # A proposal nobody confirmed.
    await store_call(storage, sparrow, minutes_ago=200)
    await store_call(storage, jay, minutes_ago=210, score=0.03)
    await store_call(storage, "Coyote/Wolf", minutes_ago=300, review=("confirmed", "Coyote/Wolf"))


EXPECTED_COUNTS = {
    "corrected": {"American Robin": 3, "Song Sparrow": 2, "Blue Jay": 1, "Coyote/Wolf": 1},
    "model": {"American Robin": 5, "Song Sparrow": 1, "Blue Jay": 1, "Coyote/Wolf": 1},
    "confirmed": {"American Robin": 1, "Song Sparrow": 1, "Coyote/Wolf": 1},
}


@pytest.mark.parametrize("basis", BASES)
async def test_every_page_counts_the_same_calls_on_each_basis(served, basis: str) -> None:
    client, storage = served
    await store_reviewed_calls(storage)
    expected = EXPECTED_COUNTS[basis]

    labels = await answer_of(client, "labels", window="24h", basis=basis)
    assert {row["label"]: row["count"] for row in labels["labels"]} == expected
    daily = await answer_of(client, "daily", basis=basis)
    assert dict(zip(daily["labels"], daily["label_totals"], strict=True)) == expected
    assert (labels["total"], daily["total"], sum(daily["bucket_totals"])) == (sum(expected.values()),) * 3
    assert labels["basis"] == daily["basis"] == basis
    for label, count in expected.items():
        detail = await answer_of(client, f"labels/{label}", window="24h", basis=basis)
        heatmap = await answer_of(client, "heatmap", window="24h", basis=basis, label=label)
        assert (detail["total"], len(detail["recent"]), heatmap["located_calls"]) == (count,) * 3, label
    assert (await answer_of(client, "heatmap", window="24h", basis=basis))["located_calls"] == sum(expected.values())


async def test_corrected_is_the_default_and_an_unknown_basis_is_refused(served) -> None:
    client, storage = served
    await store_reviewed_calls(storage)
    for route in COUNTING_ROUTES:
        default = await answer_of(client, route)
        assert default == await answer_of(client, route, basis="corrected")
        assert default["basis"] == "corrected"
        for basis in ("guess", "", "Corrected"):
            refused = await client.get(f"/api/v1/analytics/{route}", params={"basis": basis})
            assert refused.status_code == 422, (route, basis)


@pytest.mark.parametrize("basis", BASES)
async def test_every_nonzero_number_opens_exactly_its_calls(served, basis: str) -> None:
    client, storage = served
    await store_reviewed_calls(storage)
    daily = await answer_of(client, "daily", basis=basis, tz="America/Chicago")
    edges = [*daily["bucket_starts"], daily["end"]]
    opened = 0
    for label, row in zip(daily["labels"], daily["counts"], strict=True):
        for index, count in enumerate(row):
            if count:
                period = {"start": edges[index], "end": edges[index + 1]}
                pages = await all_pages(client, label=label, basis=basis, limit=1, **period)
                assert [page["total"] for page in pages] == [count] * len(pages)
                assert len(set(ids_of(pages))) == count
                opened += count
    assert opened == daily["total"]
    for row in (await answer_of(client, "labels", window="24h", basis=basis))["labels"]:
        listed = await answer_of(client, "detections", window="24h", basis=basis, label=row["label"])
        assert listed["total"] == len(listed["detections"]) == row["count"]


async def test_totals_cover_all_labels_not_only_those_shown(served) -> None:
    client, storage = served
    for index in range(70):
        await store_call(storage, f"Species {index:02d}")
    await store_call(storage, "Species 69")
    daily = await answer_of(client, "daily")
    assert (daily["total"], sum(daily["bucket_totals"]), daily["label_count"], len(daily["labels"])) == (71, 71, 70, 64)
    assert daily["labels"][:2] == ["Species 69", "Species 00"]
    assert sum(daily["label_totals"]) == 65
    labels = await answer_of(client, "labels", window="24h")
    assert (labels["total"], labels["label_count"], len(labels["labels"])) == (71, 70, 70)


async def test_calls_with_a_low_id_score_are_counted_and_listed_unless_a_score_is_asked_for(served) -> None:
    client, storage = served
    uncertain = await store_call(storage, score=0.05)
    clear = await store_call(storage, score=0.8)
    assert set(ids_of(await all_pages(client))) == {uncertain, clear}
    assert (await answer_of(client, "daily"))["total"] == 2
    for route in ("daily", "labels", "labels/American Robin", "detections"):
        assert (await answer_of(client, route, min_label_confidence=0.4))["total"] == 1, route
    assert ids_of(await all_pages(client, min_label_confidence=0.4)) == [clear]
    assert (await client.get("/api/v1/analytics/daily", params={"min_label_confidence": "nan"})).status_code == 422


async def test_a_label_gets_the_category_most_of_its_calls_have(served) -> None:
    client, storage = served
    for category in ("animal", "bird", "bird"):
        await store_call(storage, "Coyote", category=category)
    await store_call(storage, "American Robin", review=("confirmed", "Song Sparrow"))
    rows = (await answer_of(client, "labels"))["labels"]
    assert {row["label"]: row["category"] for row in rows} == {"Coyote": "bird", "Song Sparrow": "reviewed bird"}
    model = (await answer_of(client, "labels", basis="model"))["labels"]
    assert {row["label"]: row["category"] for row in model} == {"Coyote": "bird", "American Robin": "bird"}
