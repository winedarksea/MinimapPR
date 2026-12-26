"""Random link, server, host, node and clock trouble for the outage records.

``run_scenario(seed)`` plays minutes of it against a real ``AudioOutageRecorder``;
``Simulation.differences`` then compares what that recorded with what happened.
"""

from __future__ import annotations

from minimappr.core.audio_loss_events import NANOSECONDS_PER_SECOND
from tests.audio_loss_simulator import SETTLE_SECONDS, Simulation
from tests.audio_outage_fixtures import FRAME_SECONDS

_STEPS_SECONDS = (3, -3, 30, -30, 3_600, -3_600)


class RandomTroubles(Simulation):
    async def play(self) -> None:
        await self._start_server()
        await self.advance(20.0)
        troubles = (
            self._link_outage,
            self._outage_train,
            self._recurring_stalls,
            self._loss_inside_the_node,
            self._reboot,
            self._reboot_during_backlog,
            self._server_restart,
            self._server_restart_and_stalls,
            self._server_restart_during_link_outage,
            self._server_restart_during_backlog,
            self._host_restart,
            self._blocked_database,
        )
        for _ in range(self.random.randint(3, 7)):
            trouble = self.random.choice(troubles)
            self.log.append(f"{self.clock.seconds:.1f} {trouble.__name__}")
            await trouble()
            if self.random.random() < 0.8:
                await self._catch_up()
            await self.advance(self.random.choice((0.5, 2.0, 4.0, 8.0, 15.0, 40.0)))
        await self._catch_up()
        await self.advance(SETTLE_SECONDS)
        await self._stop_server(killed=False)

    async def _catch_up(self) -> None:
        def is_behind() -> bool:
            return len(self.held) >= self.batch_frames or (
                bool(self.interruptions) and self.newest_captured_seconds < self.interruptions[-1].end_seconds
            )

        while is_behind():
            await self.advance(FRAME_SECONDS)

    def _link_goes_down(self) -> None:
        self._deliver_overtaken()
        self.link_is_up = False

    async def _link_outage(self) -> None:
        self._link_goes_down()
        await self.advance(self.random.uniform(0.6, 40.0))
        self.link_is_up = True

    async def _stalls(self, count: int, *, apart: tuple[float, float]) -> None:
        for _ in range(count):
            await self.advance(self.random.uniform(*apart))
            self._link_goes_down()
            await self.advance(self.random.uniform(0.6, 4.0))
            self.link_is_up = True

    async def _recurring_stalls(self) -> None:
        await self._stalls(self.random.randint(3, 20), apart=(3.0, 8.0))

    async def _outage_train(self) -> None:
        for _ in range(self.random.randint(2, 4)):
            await self._link_outage()
            await self.advance(self.random.uniform(0.1, 5.0))

    async def _loss_inside_the_node(self) -> None:
        self.node_is_capturing = False
        await self.advance(self.random.uniform(0.3, 6.0))
        self.node_is_capturing = True

    async def _reboot(self) -> None:
        self._deliver_overtaken()
        self.held.clear()
        self.clock.seconds += self.random.uniform(0.5, 8.0)
        self.node.reboot(boot_session=f"boot-{self.ticks}", boot_id=self.ticks)
        self.lost_before_next, self.node_rebooted = 0, True

    async def _reboot_during_backlog(self) -> None:
        await self._link_outage()
        await self.advance(self.random.choice((0.1, 0.5, 1.0, 3.0)))
        await self._reboot()

    async def _server_restart(self) -> None:
        killed = self.random.random() < 0.5
        if killed:
            await self._catch_up()
            await self.advance(SETTLE_SECONDS)
        await self._stop_server(killed=killed)
        await self.advance(self.random.choice((0.5, 4.0, self.random.uniform(4.0, 60.0))))
        if self.random.random() < 0.5:
            self._step_clock()
        await self._start_server()

    async def _server_restart_and_stalls(self) -> None:
        await self._server_restart()
        await self._stalls(self.random.randint(1, 3), apart=(0.3, 4.0))
        if self.random.random() < 0.5:
            await self._link_outage()

    async def _server_restart_during_link_outage(self) -> None:
        await self._catch_up()
        await self.advance(SETTLE_SECONDS)
        self._link_goes_down()
        await self.advance(self.random.uniform(1.0, 30.0))
        for _ in range(self.random.randint(1, 2)):
            await self._stop_server(killed=self.random.random() < 0.5)
            await self.advance(self.random.uniform(0.5, 30.0))
            await self._start_server()
            await self.advance(self.random.uniform(1.0, 15.0))
        self.link_is_up = True

    async def _server_restart_during_backlog(self) -> None:
        await self._link_outage()
        await self.advance(self.random.uniform(0.1, 4.0))
        await self._stop_server(killed=False)
        await self.advance(self.random.uniform(0.5, 30.0))
        await self._start_server()

    async def _host_restart(self) -> None:
        await self._catch_up()
        await self.advance(SETTLE_SECONDS)
        await self._stop_server(killed=self.random.random() < 0.5)
        await self.advance(self.random.uniform(20.0, 90.0))
        self.host_boots += 1
        self.host_booted_seconds = self.clock.seconds - self.random.uniform(5.0, 15.0)
        self.host_restarted = True
        normal_uploads = self.uploads_per_frame
        if self.random.random() < 0.5:
            self._step_clock()
            # See the module's text: with a wrong clock, a slow backlog hides the cause.
            self.uploads_per_frame = max(normal_uploads, 3)
        await self._start_server()
        await self._catch_up()
        self.uploads_per_frame = normal_uploads

    async def _blocked_database(self) -> None:
        self.storage.is_failing = True
        await self.advance(self.random.uniform(1.0, 20.0))
        if self.random.random() < 0.5:
            await self._link_outage()
            await self.advance(self.random.uniform(1.0, 20.0))
        self.storage.is_failing = False

    def _step_clock(self) -> None:
        seconds = self.random.choice(_STEPS_SECONDS)
        self.log.append(f"{self.clock.seconds:.1f} clock step {seconds}")
        self.clock.wall_offset_ns += seconds * NANOSECONDS_PER_SECOND
        self.node.clock_error_ns -= seconds * NANOSECONDS_PER_SECOND
        self.clock_step_seconds += seconds


async def run_scenario(seed: int) -> RandomTroubles:
    simulation = RandomTroubles(seed)
    await simulation.play()
    return simulation
