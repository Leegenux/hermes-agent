"""In-band restart scheduling, kept separate from shutdown teardown phases."""

class GatewayRestartControlMixin:
    """Schedule one host restart and let explicit force escalate its existing waits."""

    def request_restart(self, *, detached: bool = False, via_service: bool = False, force: bool = False) -> bool:
        from gateway.restart_when_idle import force_restart, request_restart

        if force:
            if getattr(self, "_restart_force_event", None) is not None and self._restart_force_event.is_set():
                return False
            return force_restart(self, detached=detached, via_service=via_service)
        return request_restart(self, detached=detached, via_service=via_service)
