"""A link to the fake Reolink camera that delays, loses or refuses orders to the motor."""

from __future__ import annotations

import asyncio
import json
import time

import httpx


class ReolinkOrderLink:
    """Between the driver and the fake camera: decides what happens to each motor order.

    ``fate(op, number)`` gives the seconds until the camera obeys (None: it never hears of it), the
    seconds until it answers after that, and whether it refuses. Orders count per kind, from 1.
    """

    def __init__(self, camera, fate) -> None:
        self._camera, self.fate = camera, fate
        self.obeyed: list[str] = []
        self.sent: list[tuple[str, float]] = []
        self._landing: set[asyncio.Task] = set()

    async def handle(self, request: httpx.Request) -> httpx.Response:
        operation = json.loads(request.content)[0]["param"].get("op") if request.content else None
        if request.url.params["cmd"] != "PtzCtrl":
            return await self._camera._handle(request)
        self.sent.append((operation, time.monotonic()))
        kind = "Stop" if operation == "Stop" else "start"
        number = sum((sent == "Stop") == (kind == "Stop") for sent, _ in self.sent)
        obey_seconds, answer_seconds, is_refused = self.fate(kind, number)

        async def _obey_and_answer() -> httpx.Response:
            if obey_seconds is None:
                await asyncio.sleep(60.0)
            await asyncio.sleep(obey_seconds)
            if not is_refused:
                self.obeyed.append(operation)
            await asyncio.sleep(answer_seconds)
            error = {"code": 1, "error": {"rspCode": -1, "detail": "failed"}}
            return httpx.Response(200, json=[{"cmd": "PtzCtrl", **(error if is_refused else {"code": 0, "value": {}})}])

        # The camera has the request, whether or not somebody still waits for the answer.
        work = asyncio.create_task(_obey_and_answer())
        self._landing.add(work)
        try:
            return await asyncio.wait_for(asyncio.shield(work), request.extensions["timeout"]["read"])
        except TimeoutError:
            raise httpx.ReadTimeout("no answer", request=request) from None

    async def settle(self, seconds: float) -> None:
        await asyncio.sleep(seconds)
        for work in self._landing:
            work.cancel()
        await asyncio.gather(*self._landing, return_exceptions=True)


async def wait_until(condition) -> None:
    async with asyncio.timeout(10.0):
        while not condition():
            await asyncio.sleep(0.005)
