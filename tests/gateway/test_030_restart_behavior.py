"""A serial receive loop's busy burst still merges, and the loop never waits out the hold window.

Signal (``_sse_listener``) and IRC (``_receive_loop``) await ``handle_message`` before reading their
next input. A busy input held for its burst window must therefore return at once; otherwise the
burst's next input arrives only after the burst committed alone (main returned once the input was
merged into the pending slot). The reader still never runs ahead of what it returned on: a command
waits for those inputs to commit, and a chat holds at most one uncommitted burst. Real
GatewayRunner, adapter, SessionAuthority and drain over SQLite; the running turn is a stand-in.
"""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_ingress_burst import holds_busy_burst
from gateway.session_results import execution_result
from hermes_state_runtime import list_session_admissions
from tests.waiting import async_wait_until


def _rows(authority):
    return [row for sid in list(authority.sessions)
            for row in list_session_admissions(authority.db, session_id=sid, pending_only=False)]


async def _busy_owner(monkeypatch, adapter, source, **wiring):
    """Wire ``adapter`` to a real runner and authority, then start turn 'A' and hold it running."""
    runner = GatewayRunner(GatewayConfig())

    async def send(chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id='sent')
    monkeypatch.setattr(adapter, 'send', send)
    monkeypatch.setattr(adapter, 'send_typing', lambda *a, **k: asyncio.sleep(0))
    adapter.gateway_runner = runner
    runner.adapters = {adapter.platform: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='owner')
    runner._wire_adapter_handlers(adapter, **wiring)
    running, finish, executed = asyncio.Event(), asyncio.Event(), []

    async def turn(event, source, quick_key, run_generation):
        executed.append((event.text, len(event.media_urls)))
        if event.text == 'A':
            running.set()
            await finish.wait()
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    await adapter.handle_message(MessageEvent(text='A', source=source, message_id='A'))
    await asyncio.wait_for(running.wait(), 10)
    key = adapter._event_session_key(MessageEvent(text='', source=source))

    async def settle(turns):
        finish.set()
        await async_wait_until(lambda: not holds_busy_burst(adapter, key) and len(executed) >= turns and all(
            row['status'] == 'terminal' for row in _rows(authority)), timeout=15, what='the follow-ups to settle')
        await asyncio.to_thread(authority.db.close)
        return executed[1:]
    return SimpleNamespace(runner=runner, authority=authority, key=key, settle=settle)


def _signal(monkeypatch):
    from plugins.platforms.signal.adapter import SignalAdapter
    monkeypatch.setenv('SIGNAL_ALLOWED_USERS', '+15550001')
    adapter = SignalAdapter(PlatformConfig(enabled=True, extra={'account': '+15559999'}))
    return adapter, adapter.build_source(chat_id='+15550001', chat_type='dm', user_id='+15550001')


def _photo(source, tmp_path, n):
    path = tmp_path / f'p{n}.png'
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + bytes(24) + bytes([n]))
    return MessageEvent(text='', message_type=MessageType.PHOTO, source=source, message_id=f'P{n}',
                        media_urls=[str(path)], media_types=['image/png'])


def _hold_capture(monkeypatch):
    """The real media capture, held on an Event: a slow disk under the burst's commit."""
    import gateway.session_envelope as envelope
    entered, release, real = threading.Event(), threading.Event(), envelope.capture_native_media

    def held(paths):
        entered.set()
        release.wait(10)
        return real(paths)
    monkeypatch.setattr(envelope, 'capture_native_media', held)
    return entered, release


@pytest.mark.asyncio
async def test_restart_waits_for_a_held_text_queued_behind_a_slow_capture(monkeypatch, tmp_path):
    """Idle video V (slow capture), then queue-mode text B (held as a burst, then queued behind V's
    route reservation, which lets the serial reader go on), then an authorized /restart. The command
    barrier must wait until B is durably committed, not only until its FIFO position is fixed: admission
    closes after it, and an input with no row then is lost for good."""
    adapter, source = _signal(monkeypatch)
    entered, release = _hold_capture(monkeypatch)
    runner = GatewayRunner(GatewayConfig())

    async def send(chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id='sent')
    monkeypatch.setattr(adapter, 'send', send)
    monkeypatch.setattr(adapter, 'send_typing', lambda *a, **k: asyncio.sleep(0))
    adapter.gateway_runner = runner
    runner.adapters = {adapter.platform: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='owner')
    runner._wire_adapter_handlers(adapter, busy_text_mode='queue')
    monkeypatch.setattr(runner, 'request_restart', lambda **kw: setattr(runner, '_draining', True))

    executed = []
    async def turn(event, source, quick_key, run_generation):
        executed.append(event.message_id)
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    clip = tmp_path / 'clip.mp4'
    clip.write_bytes(b'video-bytes' * 1000)
    video = MessageEvent(text='', message_type=MessageType.VIDEO, source=source, message_id='V',
                         media_urls=[str(clip)], media_types=['video/mp4'])
    restart = None
    try:
        await adapter.handle_message(video)
        assert await asyncio.to_thread(entered.wait, 5)
        await adapter.handle_message(MessageEvent(text='B', source=source, message_id='B'))
        restart = asyncio.create_task(adapter.handle_message(
            MessageEvent(text='/restart', source=source, message_id='R')))
        done, _ = await asyncio.wait({restart}, timeout=2.0)
        assert not done, 'restart passed an undurable B'
        assert not runner._draining, 'restart closed admission before B committed'
    finally:
        release.set()
    await asyncio.wait_for(restart, 15)
    assert sorted(row['request_id'] for row in _rows(authority)) == ['B', 'V'], _rows(authority)
    # The stand-in for the next owner. Whether V's drain claims before or after /restart closes
    # admission is scheduling: once closed, its claim is refused and it pauses (runtime_draining),
    # leaving the rows queued. So let this owner's drains finish, then run the startup recovery
    # the next owner runs, rather than hoping a drain was still in flight when the flag flips.
    await async_wait_until(lambda: all(live.task is None or live.task.done() for live in authority.sessions.values()),
                           timeout=15, what="the draining owner's drains to exit")
    runner._draining = False
    from gateway.run_runtime import recover_profile_native_sessions
    assert set((await recover_profile_native_sessions(runner, authority)).values()) <= {'ready'}
    await async_wait_until(lambda: all(row['status'] == 'terminal' for row in _rows(authority)), timeout=15,
                           what='both turns to run')
    assert executed.count('B') == 1, executed
    await asyncio.to_thread(authority.db.close)


@pytest.mark.asyncio
async def test_restart_waits_for_a_direct_busy_input_queued_behind_a_slow_capture(monkeypatch, tmp_path):
    """The same with the default busy mode: the text is no burst, so it goes straight to the shared
    runtime, queues behind the capture and releases the reader before it is durable. With no burst commit
    to wait on, the /restart it reads next must still wait for that row (Signal live: both lost)."""
    from gateway import session_ingress_burst
    from gateway.session_authority import SessionAuthority
    from gateway.session_runtime_workers import mutation_tasks
    adapter, source = _signal(monkeypatch)
    entered, release = _hold_capture(monkeypatch)
    runner = GatewayRunner(GatewayConfig())

    async def send(chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id='sent')
    monkeypatch.setattr(adapter, 'send', send)
    adapter.gateway_runner = runner
    runner.adapters = {adapter.platform: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='owner')
    runner._wire_adapter_handlers(adapter)  # no text burst: B goes straight to dispatch_shared_busy
    monkeypatch.setattr(runner, 'request_restart', lambda **kw: setattr(runner, '_draining', True))
    executed = []
    async def turn(event, source, quick_key, run_generation):
        executed.append(event.message_id)
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    passed, real_gate = [], session_ingress_burst.burst_gate

    async def gate(adapter, event, session_key):  # the rows when the command passes the reader's barrier
        behind = await real_gate(adapter, event, session_key)
        if event.get_command() == 'restart':
            passed.append(sorted(row['request_id'] for row in _rows(authority)))
        return behind
    monkeypatch.setattr(session_ingress_burst, 'burst_gate', gate)
    clip = tmp_path / 'clip.mp4'
    clip.write_bytes(b'video bytes' * 100)
    key = runner._session_key_for_source(source)
    try:
        await adapter.handle_message(MessageEvent(text='A', source=source, message_id='A', message_type=MessageType.VIDEO,
                                                  media_urls=[str(clip)], media_types=['video/mp4']))
        assert await asyncio.to_thread(entered.wait, 5)
        await adapter.handle_message(MessageEvent(text='B', source=source, message_id='B'))
        restart = asyncio.create_task(adapter.handle_message(MessageEvent(text='/restart', source=source,
                                                                           message_id='R')))
        done, _ = await asyncio.wait({restart}, timeout=2.0)
        assert not done, 'restart passed an undurable B'
        assert not runner._draining, 'restart closed admission before B committed'
    finally:
        release.set()
    await asyncio.wait_for(restart, 10)
    try:
        assert passed == [['A', 'B']], passed
        await async_wait_until(lambda: all(live.task is None or live.task.done() for live in authority.sessions.values()), timeout=15)
        runner._draining = False
        from gateway.run_runtime import recover_profile_native_sessions
        await recover_profile_native_sessions(runner, authority)
        await async_wait_until(lambda: len(_rows(authority)) == 2 and all(row['status'] == 'terminal' for row in _rows(authority)), timeout=15)
        assert executed.count('B') == 1, executed
    finally:
        runner._draining = False
        await adapter.cancel_background_tasks()
        await async_wait_until(lambda: not mutation_tasks(authority), timeout=10)
        runner.session_store.close_all_db_handles()


