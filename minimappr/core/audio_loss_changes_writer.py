"""Saves a node's audio loss changes even if the database refuses one of them.

They are written as one transaction, so a single value it cannot hold would keep
all of them, and with every retry all later ones, from being saved.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Any

from minimappr.storage.audio_outage_store import (
    NANOSECONDS_PER_DAY,
    AudioLossChanges,
    AudioLossTotals,
    AudioOutageRow,
)

_logger = logging.getLogger(__name__)

# Raised for a value that no retry will save: too large for the database, or of a
# type that it or JSON does not know.
_UNSAVABLE_VALUE_ERRORS = (OverflowError, TypeError, ValueError, sqlite3.InterfaceError, sqlite3.ProgrammingError)


async def save_or_drop_unsavable(storage: Any, node_id: str, changes: AudioLossChanges) -> list[AudioOutageRow]:
    """Returns the records that were dropped; the daily totals count them.

    Raises only what another try may cure. By then ``changes`` holds what is left to save.
    """
    try:
        await storage.save_audio_loss_changes(node_id, changes)
        return []
    except _UNSAVABLE_VALUE_ERRORS:
        pass  # Which one it was shows when they are saved one by one.
    dropped: list[AudioOutageRow] = []
    for outage_id, row in list(changes.outages.items()):
        try:
            await storage.save_audio_loss_changes(node_id, AudioLossChanges(outages={outage_id: row}))
        except _UNSAVABLE_VALUE_ERRORS as exc:
            # It may have been saved while it was ongoing, and would stay so.
            await storage.save_audio_loss_changes(node_id, AudioLossChanges(outages={outage_id: None}))
            # The log line is all that is left of it, so it has every value.
            _logger.error("Audio outage record cannot be saved, dropped: %r: %s", exc, row)
            if row is not None:
                dropped.append(row)
                _count_without_record(changes, row)
        # Each leaves as soon as it is done, so that a failure further on repeats none.
        del changes.outages[outage_id]
    for day_start_ns, totals in list(changes.totals_by_day.items()):
        try:
            await storage.save_audio_loss_changes(node_id, AudioLossChanges(totals_by_day={day_start_ns: totals}))
        except _UNSAVABLE_VALUE_ERRORS as exc:
            _logger.error("Audio loss totals of node %s cannot be saved, dropped: %r: %s", node_id, exc, totals)
        del changes.totals_by_day[day_start_ns]
    return dropped


def _count_without_record(changes: AudioLossChanges, row: AudioOutageRow) -> None:
    if row.is_open:
        return  # Counted when it ends.
    day_start_ns = row.server_start_ns - row.server_start_ns % NANOSECONDS_PER_DAY
    changes.totals_by_day.setdefault(day_start_ns, AudioLossTotals()).outages_without_record += 1
