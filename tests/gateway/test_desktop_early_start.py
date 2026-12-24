"""Startup fast paths must keep attachment and stale-route recovery independent."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.config import GatewayConfig
from gateway.session import SessionStore
from gateway.run_runtime import open_desktop_during_connect
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle, close_storage_handles
from tests.gateway.test_session_store_stale_prune import _make_entry


def test_bulk_routes_keep_live_and_recheck_ended_across_pages(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = storage_handle(tmp_path)
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    store._db = db
    seed_session(db, "active", "telegram")
    seed_session(db, "ended", "telegram")
    db.sessions.end("ended", "session_reset")
    entries = {str(i): _make_entry(str(i), "active") for i in range(513)}
    for key in ("0", "256", "512"):
        entries[key].session_id = "ended"
    entries["missing"] = _make_entry("missing", "absent")
    assert store._routes_for_review(entries) == {"0", "256", "512"}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["clean", "drain", "crash", "dead_listener"])
async def test_early_api_waits_for_recovery_and_respects_shutdown(monkeypatch, case):
    from gateway.run_api import runtime_ready
    authority = SimpleNamespace(profile_id="fixture")
    descriptor = dict(state="starting", api_origin="http://127.0.0.1:9000", capabilities=[])
    runner = SimpleNamespace(session_runtime_descriptor=descriptor, _draining=False,
                             _deferred_unclean_recovery=case == "crash",
                             session_api=SimpleNamespace(task=SimpleNamespace(done=lambda: case == "dead_listener")))
    replay = Mock()
    async def recover(owned, *, schedule):
        assert owned is authority and schedule and not runtime_ready(runner)
        replay.assert_called_once_with(runner)
        runner._draining = case == "drain"
    runner.session_authority = authority
    authority.runner = runner
    monkeypatch.setattr("gateway.session_hosted_service.ensure_hosted_service", AsyncMock())
    monkeypatch.setattr("gateway.session_local_startup.recover_local_sessions_async", recover)
    monkeypatch.setattr("gateway.shutdown_flush.recover_gateway_pending", replay)
    await open_desktop_during_connect(runner)
    assert runtime_ready(runner) == (case == "clean")
    assert bool(descriptor["capabilities"]) == (case == "clean")
