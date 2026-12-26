"""Ends the work for a request whose client has gone away.

The server only notes that a connection is closed; the handler runs on. A read of a
year of calls then keeps a database connection for seconds that nobody waits for,
which is what switching between Analysis pages does.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import Request, Response
from fastapi.routing import APIRoute

# Nobody receives it. The number is nginx's for "client closed request".
_CLIENT_CLOSED_REQUEST = 499


class EndsWithItsClientRoute(APIRoute):
    """For routers that only read: ``APIRouter(route_class=EndsWithItsClientRoute)``.

    The handler is cancelled wherever it waits, so it must have nothing to finish.
    It listens for the request's messages, so the handlers cannot take a body.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.methods != {"GET"} or self.body_field is not None:
            raise ValueError(f"{self.path}: only a GET without a body can end with its client")

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        answer = super().get_route_handler()

        async def answer_while_the_client_waits(request: Request) -> Response:
            answering = asyncio.create_task(answer(request))
            leaving = asyncio.create_task(_client_has_left(request))
            try:
                await asyncio.wait({answering, leaving}, return_when=asyncio.FIRST_COMPLETED)
                if answering.done():
                    return answering.result()
                leaving.result()
                return Response(status_code=_CLIENT_CLOSED_REQUEST)
            finally:
                answering.cancel()
                leaving.cancel()
                # Only once the handler has let go of what it held.
                await asyncio.gather(answering, leaving, return_exceptions=True)

        return answer_while_the_client_waits


async def _client_has_left(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass
