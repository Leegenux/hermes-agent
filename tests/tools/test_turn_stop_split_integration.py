"""Turn finalization and native explicit-stop admissions, without model/network calls."""
from __future__ import annotations

from persistence_assembly import store_location
from agent.agent_init_session import stand_in_interface
import asyncio
import threading
from types import SimpleNamespace

import pytest

from hermes_state import SessionDB
from tests.waiting import async_wait_until
from tests.tools.test_agent_root_wake import (
    _clean, _gateway, _root, _child, _send, _root_wake_rows,
)


@pytest.mark.parametrize("hard", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_real_finalize_turn_preserves_ordinary_tree_but_not_explicit_stop(tmp_path, hard, explicit):
    from tests.agent.test_skip_background_review import _make_agent, _stub_agent_for_finalize
    from tests.tools.test_collaboration_shutdown_gate import _live_child, _send as send_to
    from agent.interrupt_control import interrupted_during_api_call_reason
    from agent.turn_finalizer import finalize_turn
    from tools.delegate_tool_collab import get_message, tree
    from tools.delegate_tool_messages import finish_collaboration_run, note_user_stop

    root = _make_agent(skip_background_review=True)
    clear_interrupt = root.clear_interrupt
    _stub_agent_for_finalize(root)
    root.clear_interrupt = clear_interrupt  # exercise native flag clearing, not the fixture's mock
    db = SessionDB(tmp_path / "state.db")
    root.session_id = "root-real-finalizer"
    root._session_db = db
    root._delegate_profile_key = str(store_location(stand_in_interface(db).scope))
    root._delegate_root_session_id = None
    root._delegate_parent_ref = None
    root._subagent_id = None
    root.status = "running"
    root._current_turn_id = "turn-real-finalizer"
    db.create_session(root.session_id, "cli")
    sender = _live_child(root, "sa-finalizer-sender")
    target = _live_child(root, "sa-finalizer-target")
    try:
        assert send_to(root, sender, "sa-finalizer-target", "msg-full-finalizer")["state"] == "accepted"
        root.interrupt("next message", hard_cancel=hard)
        reason = interrupted_during_api_call_reason(root)
        if explicit:
            assert note_user_stop(str(store_location(stand_in_interface(db).scope)), root.session_id, root_agent=root)
        result = finalize_turn(
            root, final_response="", api_call_count=1, interrupted=True, failed=False,
            messages=[{"role": "user", "content": "task"}], conversation_history=[],
            effective_task_id="fixture", turn_id="turn-real-finalizer", user_message="task",
            original_user_message="task", _should_review_memory=False, _turn_exit_reason=reason,
        )
        assert not root._interrupt_requested
        assert result["interrupted"] is True
        assert not result.get("cleanup_errors"), result
        finish_collaboration_run(root, result)
        assert tree(str(store_location(stand_in_interface(db).scope)), root.session_id)["state"] == ("stopped" if explicit else "active")
        assert get_message(str(store_location(stand_in_interface(db).scope)), "msg-full-finalizer")["state"] == ("rejected" if explicit else "accepted")
        assert target._interrupt_requested is explicit
        if not explicit:
            assert send_to(root, sender, "sa-finalizer-target", "msg-after-finalizer")["state"] == "accepted"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_gateway_process_stop_stops_real_idle_tree_and_queued_wake(tmp_path, monkeypatch):
    from gateway.session_ancillary import stop_processes
    from tools.delegate_tool_collab import get_message, tree

    _runner, authority, ref, actor, db = await _gateway(tmp_path, monkeypatch)
    root = _root(ref, db)
    child = _child(root)
    try:
        assert (await asyncio.to_thread(_send, child, "msg-process-stop"))["state"] == "accepted"
        connection = SimpleNamespace(authority=authority, actor=actor)
        result = await stop_processes(connection, ref, {"session_id": ref.session_id})
        assert result == {"killed": 0, "delegations": 0}
        assert tree(str(store_location(stand_in_interface(db).scope)), ref.session_id)["state"] == "stopped"
        assert get_message(str(store_location(stand_in_interface(db).scope)), "msg-process-stop")["state"] == "rejected"
        assert child._interrupt_requested
        assert _root_wake_rows(authority, ref)[0]["status"] == "terminal"
    finally:
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("durable_first", [False, True])
async def test_real_stop_and_turn_cancel_interleave_without_losing_stop(tmp_path, monkeypatch, durable_first):
    from tools import delegate_tool_messages as messages
    from tools.delegate_tool_collab import get_message, tree

    runner, authority, ref, actor, db = await _gateway(tmp_path, monkeypatch)
    root = _root(ref, db)
    child = _child(root)
    admitted, release = threading.Event(), threading.Event()
    original = messages.note_user_stop

    def held_admission(*args, **kwargs):
        if durable_first:
            result = original(*args, **kwargs)
        admitted.set()
        assert release.wait(10), "test did not release the explicit admission"
        return result if durable_first else original(*args, **kwargs)

    monkeypatch.setattr(messages, "note_user_stop", held_admission)
    route = authority.sessions[ref.session_id].route
    monkeypatch.setattr(runner.session_store, "peek_session_id", lambda _route: ref.session_id)
    stop = None
    try:
        assert (await asyncio.to_thread(_send, child, "msg-racing-stop"))["state"] == "accepted"
        stop = asyncio.create_task(runner._hm_stop_owner_turn(route))
        await async_wait_until(admitted.is_set, timeout=10, what="explicit stop entered its real worker")
        assert tree(str(store_location(stand_in_interface(db).scope)), ref.session_id)["state"] == ("stopped" if durable_first else "active")
        await authority.interrupt(actor, ref, authority._handle(ref).execution_generation)
        release.set()
        await stop
        assert tree(str(store_location(stand_in_interface(db).scope)), ref.session_id)["state"] == "stopped"
        assert get_message(str(store_location(stand_in_interface(db).scope)), "msg-racing-stop")["state"] == "rejected"
        assert _root_wake_rows(authority, ref)[0]["status"] == "terminal"
        assert child._interrupt_requested
        late = await asyncio.to_thread(_send, child, "msg-too-late")
        assert late["accepted"] is False, late
    finally:
        release.set()
        if stop is not None:
            await stop
        db.close()


@pytest.mark.asyncio
async def test_viewer_close_cancels_queued_root_wake(tmp_path, monkeypatch):
    from gateway import session_viewer_close
    from tools.delegate_tool_collab import tree

    _runner, authority, ref, _actor, db = await _gateway(tmp_path, monkeypatch)
    root = _root(ref, db)
    child = _child(root)
    observed = []

    async def observe_settlement(*args):
        observed.append(_root_wake_rows(authority, ref)[0]["status"])

    monkeypatch.setattr(session_viewer_close, "_store_and_settle", observe_settlement)
    try:
        assert (await asyncio.to_thread(_send, child, "msg-viewer-close"))["state"] == "accepted"
        assert _root_wake_rows(authority, ref)[0]["status"] == "queued"
        await session_viewer_close.close_viewer_session(authority, ref.session_id, "cli_close")
        assert tree(str(store_location(stand_in_interface(db).scope)), ref.session_id)["state"] == "stopped"
        assert child._interrupt_requested
        assert len(observed) == 1
        assert _root_wake_rows(authority, ref)[0]["status"] == "terminal"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_old_close_cannot_overwrite_new_close_while_cancelling_wakes(tmp_path, monkeypatch):
    from gateway import session_viewer_close as closes
    from tools import delegate_tool_wake

    _runner, authority, ref, _actor, db = await _gateway(tmp_path, monkeypatch)
    root = _root(ref, db)
    child = _child(root)
    loop = asyncio.get_running_loop()
    newer = closes._PendingClose("tui_close")
    replaced = threading.Event()

    async def reattach_and_close_again():
        # The real reattach clears pending; the next close installs and persists its own identity.
        authority.pending_closes.pop(ref.session_id, None)
        authority.pending_closes[ref.session_id] = newer
        await asyncio.to_thread(closes._persist_close, authority, ref.session_id, newer.record)
        replaced.set()

    def cancel_with_newer_close(*args):
        try:
            if asyncio.get_running_loop() is loop:
                return 0
        except RuntimeError:
            pass
        if not replaced.is_set():
            asyncio.run_coroutine_threadsafe(reattach_and_close_again(), loop).result(timeout=10)
        return 0  # Keep the queued wake blocking the FIFO so neither close settles as idle.

    monkeypatch.setattr(delegate_tool_wake, "cancel_root_wakes", cancel_with_newer_close)
    try:
        assert (await asyncio.to_thread(_send, child, "msg-pending-race"))["state"] == "accepted"
        await closes.close_viewer_session(authority, ref.session_id, "cli_close")
        assert replaced.is_set()
        assert authority.pending_closes[ref.session_id] is newer
        assert authority.persistence.runtime.viewer_close(ref.session_id) == newer.record
    finally:
        db.close()
