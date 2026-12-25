"""Every outage record against the truth, over random combinations of trouble."""

from __future__ import annotations

import pytest

from tests.audio_loss_troubles import run_scenario


@pytest.mark.parametrize("first_seed", range(0, 200, 20))
async def test_records_say_what_really_happened(first_seed: int) -> None:
    for seed in range(first_seed, first_seed + 20):
        simulation = await run_scenario(seed)
        differences = simulation.differences()
        assert not differences, "\n".join([f"seed {seed}", *simulation.log, *differences])
