"""Private short-lived ordering for native ingress, not a turn queue."""
import asyncio
from dataclasses import dataclass, field


@dataclass(eq=False)
class StartupOwner:
    authority: object
    route: str
    epoch: int
    previous: 'StartupOwner | None'
    ready: asyncio.Future = field(default_factory=lambda: asyncio.get_running_loop().create_future())
    lifecycle: asyncio.Future = field(default_factory=lambda: asyncio.get_running_loop().create_future())
    write_settled: asyncio.Future = field(default_factory=lambda: asyncio.get_running_loop().create_future())
    write_bound: bool = False
    finished: bool = False
    admission_started: bool = False

    def bind_write(self):
        self.write_bound = True

    async def wait_previous(self, authority, route):
        if authority is not self.authority or route != self.route:
            from persistence.core.errors import AuthorityRefusal
            raise AuthorityRefusal('stale_generation', field='route')
        previous = self.previous
        while previous is not None:
            if previous.epoch == self.epoch or previous.admission_started:
                await asyncio.shield(previous.ready)
                return
            if previous.write_bound:
                await asyncio.shield(previous.write_settled)
            previous = previous.previous

    def finish(self):
        if self.finished:
            return
        self.finished = True
        if not self.lifecycle.done():
            self.lifecycle.set_result(None)
        self._release_when_safe()

    def _release_when_safe(self, _ignored=None):
        if self.ready.done():
            return
        previous = self.previous
        while previous is not None:
            dependency = (previous.ready if previous.epoch == self.epoch or previous.admission_started
                          else previous.write_settled if previous.write_bound else None)
            if dependency is not None and not dependency.done():
                dependency.add_done_callback(self._release_when_safe)
                return
            previous = previous.previous
        if self.write_bound and not self.write_settled.done():
            self.write_settled.add_done_callback(self._release_when_safe)
            return
        self.ready.set_result(None)
        tails = self.authority.__dict__.get('_native_startup_tails', {})
        if tails.get(self.route) is self:
            tails.pop(self.route, None)


def attach(runner, event, route):
    if event.get_command() or getattr(event, 'internal', False):
        return None
    from gateway.session_authority import capture_arrival_epoch
    arrival = capture_arrival_epoch(runner, event.source, route)
    if arrival is None:
        return None
    tails = arrival.authority.__dict__.setdefault('_native_startup_tails', {})
    previous = tails.get(route)
    owner = StartupOwner(arrival.authority, route, arrival.epoch, previous)
    tails[route] = owner
    event._native_startup_owner = owner
    # Reuse authority mutation lifecycle so shutdown cannot miss pre-admission work.
    from gateway.session_runtime_workers import track_mutation
    async def until_ready():
        await asyncio.shield(owner.lifecycle)
    track_mutation(arrival.authority, until_ready())
    return owner
