"""Runs the steps of a housekeeping cycle and remembers how each one last went.

A failing step must not keep the data of the others from being removed, and must stay
visible until it works again: the log line alone is easily missed while a disk fills.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# In a step's summary: the tables it could not clean, each with its error.
FAILED_TABLES_KEY = "failed_tables"


@dataclass(slots=True)
class CleanupStepHistory:
    last_error: str | None = None
    last_error_ns: int | None = None
    last_success_ns: int | None = None
    is_failing: bool = False

    def as_status(self) -> dict[str, Any]:
        return {
            "is_failing": self.is_failing,
            "last_error": self.last_error,
            "last_error_ns": self.last_error_ns,
            "last_success_ns": self.last_success_ns,
        }


class CleanupStepRunner:
    def __init__(self) -> None:
        self._history_by_step: dict[str, CleanupStepHistory] = {}

    async def run(self, step_name: str, step: Awaitable[Any]) -> Any:
        """The step's result, or ``{"error": ...}``. Steps that are not due or held back are not run through here,
        so their last failure stays visible."""
        history = self._history_by_step.setdefault(step_name, CleanupStepHistory())
        try:
            result = await step
        except Exception as error:  # noqa: BLE001 - the data of the other steps must still be removed
            logger.exception("Cleanup step failed, the others go on: %s", step_name)
            self._record_failure(history, describe_error(error))
            return {"error": history.last_error}
        failed_tables = result.get(FAILED_TABLES_KEY) if isinstance(result, dict) else None
        if failed_tables:
            self._record_failure(history, "; ".join(f"{table}: {error}" for table, error in failed_tables.items()))
        else:
            history.is_failing = False
            history.last_success_ns = time.time_ns()
        return result

    @property
    def any_step_is_failing(self) -> bool:
        return any(history.is_failing for history in self._history_by_step.values())

    def status(self) -> dict[str, dict[str, Any]]:
        return {name: history.as_status() for name, history in self._history_by_step.items()}

    @staticmethod
    def _record_failure(history: CleanupStepHistory, error: str) -> None:
        history.is_failing = True
        history.last_error = error
        history.last_error_ns = time.time_ns()


def describe_error(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"
