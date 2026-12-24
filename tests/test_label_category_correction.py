"""Start-up correction of ``labels`` rows the old substring fallback misfiled."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from minimappr.core.label_category_correction import correct_persisted_name_fallback_label_categories
from minimappr.core.taxonomy import RuntimeTaxonomyProvider
from minimappr.storage.db import Storage

# name -> (category, source)
OLD_FALLBACK_ROWS = {
    "Carnatic music": ("vehicle", "yamnet"),
    "Shuffling cards": ("vehicle", "routing"),
    "Pizzicato": ("wildlife", "yamnet"),
    "Machine gun": ("vehicle", "yamnet"),
    "Chewing, mastication": ("wildlife", "yamnet"),
}
UNTOUCHED_ROWS = {
    # Operator: reviewed, set to something the fallback never said, or configured in taxonomy.json.
    "Scary music": ("vehicle", "review"),
    "scarecrow rattle": ("security", "yamnet"),
    "carport gate": ("vehicle", "yamnet"),
    # Still right.
    "Car": ("vehicle", "yamnet"),
    "Gunshot, gunfire": ("security", "yamnet"),
    "smoke_alarm": ("security", "routing"),
    "Speech": ("human", "yamnet"),
    "Music": ("unknown", "yamnet"),
    # A species: the BirdNET correction owns it, and "delicate" contains "cat".
    "northern cardinal": ("vehicle", "birdnet"),
    "delicate prinia-like bush warbler": ("wildlife", "birdnet"),
}


async def _seeded_storage(tmp_path: Path, rows: dict[str, tuple[str, str]]) -> Storage:
    storage = Storage(tmp_path / "labels.db")
    await storage.initialize()
    for name, (category, source) in rows.items():
        await storage.upsert_label(name=name, category=category, source=source, created_ns=7)
    return storage


async def _stored_rows(storage: Storage) -> dict[str, tuple[str, str]]:
    return {row["name"]: (row["category"], row["source"]) for row in await storage.list_labels()}


@pytest.mark.asyncio
async def test_only_rows_filed_by_the_old_fallback_are_corrected_and_a_second_run_changes_nothing(
    tmp_path: Path,
) -> None:
    storage = await _seeded_storage(tmp_path, {**OLD_FALLBACK_ROWS, **UNTOUCHED_ROWS})
    try:
        provider = RuntimeTaxonomyProvider(label_to_category={"carport gate": "vehicle"})
        before = {row["name"]: row for row in await storage.list_labels()}

        corrected = await correct_persisted_name_fallback_label_categories(storage, provider)

        assert sorted(corrected) == sorted(OLD_FALLBACK_ROWS)
        stored = await _stored_rows(storage)
        for name, (_, source) in OLD_FALLBACK_ROWS.items():
            assert stored[name] == ("security" if name == "Machine gun" else "unknown", source)
        assert {name: stored[name] for name in UNTOUCHED_ROWS} == UNTOUCHED_ROWS
        after = {row["name"]: row for row in await storage.list_labels()}
        for name, row in before.items():
            assert {**after[name], "category": None} == {**row, "category": None}

        assert await correct_persisted_name_fallback_label_categories(storage, provider) == []
        assert {row["name"]: row for row in await storage.list_labels()} == after
        # What the server then learns from the table at start.
        provider.merge_labels(await storage.list_labels())
        assert provider.category_for_label("Carnatic music") == "unknown"
        assert provider.category_for_label("Scary music") == "vehicle"
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_a_reviewed_row_keeps_its_category_after_the_classifier_reports_the_label_again(
    tmp_path: Path,
) -> None:
    """The classifier re-writes the row on every detection. That must not relabel
    the operator's answer as the classifier's, or a later start would correct it."""
    storage = await _seeded_storage(tmp_path, {"Scary music": ("vehicle", "review")})
    try:
        await storage.upsert_label(name="Scary music", category="vehicle", source="yamnet", created_ns=8)
        assert await correct_persisted_name_fallback_label_categories(storage, RuntimeTaxonomyProvider()) == []
        assert await _stored_rows(storage) == {"Scary music": ("vehicle", "review")}
        # A different category is a different answer, so it carries its own source.
        await storage.upsert_label(name="Scary music", category="human", source="yamnet", created_ns=9)
        assert await _stored_rows(storage) == {"Scary music": ("human", "yamnet")}
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("typed_category", ["vehicle", "Vehicle"])
async def test_a_category_an_operator_gave_in_a_detection_review_is_left_alone(
    tmp_path: Path, typed_category: str
) -> None:
    """Rows written before the source was kept: the review itself is the evidence."""
    storage = await _seeded_storage(tmp_path, OLD_FALLBACK_ROWS)
    try:
        await _insert_reviewed_detection(storage, review_label="Carnatic music", review_label_category=typed_category)
        corrected = await correct_persisted_name_fallback_label_categories(storage, RuntimeTaxonomyProvider())
        assert "Carnatic music" not in corrected
        assert (await _stored_rows(storage))["Carnatic music"] == ("vehicle", "yamnet")
        assert "Shuffling cards" in corrected
    finally:
        await storage.close()


async def _insert_reviewed_detection(storage: Storage, *, review_label: str, review_label_category: str) -> None:
    row = {
        "id": "det-1", "event_id": "ev-1", "source_type": "acoustic", "timestamp_ns": 1, "toa_ns": 1, "tor_ns": 1,
        "time_quality": "gps", "x": 0.0, "y": 0.0, "z": 0.0, "confidence": 0.9, "gdop": 1.0,
        "label": review_label, "label_confidence": 0.9, "reference_sensor": "s", "source_sensors_json": "[]",
        "tdoa_json": "{}", "classifier_scores_json": "{}", "feature_summary_json": "{}",
        "review_state": "confirmed", "review_label": review_label, "review_label_category": review_label_category,
    }
    db = storage._require_db()
    await db.execute(
        f"INSERT INTO detections ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})", tuple(row.values())
    )
    await db.commit()


@pytest.mark.asyncio
async def test_combined_runtime_corrects_labels_before_the_fusion_node_loads_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from minimappr import runtime_bootstrap

    class StopStartup(Exception):
        pass

    storage = await _seeded_storage(tmp_path, OLD_FALLBACK_ROWS)
    categories_seen_by_fusion_node: dict[str, tuple[str, str]] = {}

    async def fusion_node_start() -> None:
        categories_seen_by_fusion_node.update(await _stored_rows(storage))
        raise StopStartup

    monkeypatch.setattr(runtime_bootstrap, "_register_capture_rerender_handler", lambda app: None)
    try:
        with pytest.raises(StopStartup):
            await runtime_bootstrap._start_combined_runtime_background_tasks(
                SimpleNamespace(state=SimpleNamespace()),
                cleanup_loop=None,
                ble_tracking_loop=None,
                environment_provider=SimpleNamespace(bootstrap=lambda rows: None),
                federation=None,
                fusion_node=SimpleNamespace(taxonomy_provider=RuntimeTaxonomyProvider(), start=fusion_node_start),
                ingest_spool_consumer=None,
                ingest_stream_consumer_enabled=False,
                install_site_origin_anchor=None,
                maintain_ingest_stream_consumer=None,
                settings=None,
                storage=storage,
            )
        assert {category for category, _ in categories_seen_by_fusion_node.values()} == {"unknown", "security"}
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_a_review_typed_with_capitals_stays_a_review_when_the_classifier_writes_it_lower_cased(
    tmp_path: Path,
) -> None:
    storage = await _seeded_storage(tmp_path, {"Scary music": ("Vehicle", "review")})
    try:
        await storage.upsert_label(name="Scary music", category="vehicle", source="yamnet", created_ns=8)
        assert await _stored_rows(storage) == {"Scary music": ("vehicle", "review")}
    finally:
        await storage.close()
