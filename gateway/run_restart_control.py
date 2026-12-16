"""In-band restart scheduling, kept separate from shutdown teardown phases."""

class GatewayRestartControlMixin:
    """Schedule one host restart and let explicit force escalate its existing waits."""

    def request_restart(self, *, detached: bool = False, via_service: bool = False, force: bool = False) -> bool:
        from gateway.restart_when_idle import force_restart, request_restart

        if force:
            if getattr(self, "_restart_force_event", None) is not None and self._restart_force_event.is_set():
                return False
            # Once stop owns the relaunch plan, escalate its drain in place.
            # A plain shutdown must never be converted into a restart.
            stop = getattr(self, "_stop_task", None)
            if stop is not None:
                if not self._restart_requested or stop.done():
                    return False
                import asyncio
                if getattr(self, "_restart_force_event", None) is None:
                    self._restart_force_event = asyncio.Event()
                self._restart_force_event.set()
                return True
            return force_restart(self, detached=detached, via_service=via_service)
        return request_restart(self, detached=detached, via_service=via_service)
