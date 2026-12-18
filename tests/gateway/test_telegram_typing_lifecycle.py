"""Offline foreground typing through real Telegram adapters and turn hooks."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from plugins.platforms.telegram.adapter import TelegramAdapter

CHAT = '-1001234567'
A, B = {'thread_id': '11'}, {'thread_id': '22'}


def adapter():
    obj = TelegramAdapter(PlatformConfig(enabled=True, token='offline-test'))
    obj._bot = SimpleNamespace(send_chat_action=AsyncMock(return_value=True))
    return obj


def stream(obj):
    runner = object.__new__(GatewayRunner)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id=CHAT, chat_type='group', thread_id='11')
    config = SimpleNamespace(cursor='', edit_interval=1, buffer_threshold=1, transport='edit')
    _, finalize = runner._build_stream_consumer_config(source, config, obj, on_missing_cursor='raise')
    return runner, source, finalize


@pytest.mark.asyncio
async def test_finalizing_and_stopping_sibling_cannot_leak_or_clear_pause():
    obj = adapter()
    _, _, finalize = stream(obj)
    finalize()
    await obj.send_typing(CHAT, B)
    await obj._stop_typing_refresh(CHAT, metadata=B)
    await obj.send_typing(CHAT, A)
    assert [c.kwargs['message_thread_id'] for c in obj._bot.send_chat_action.await_args_list] == [22]
    await obj._stop_typing_refresh(CHAT, metadata=A)
    assert not obj._typing_paused


@pytest.mark.asyncio
async def test_queued_continuation_releases_stream_pause():
    obj = adapter()
    runner, source, finalize = stream(obj)
    runner._delivery_adapter_for = lambda source: obj
    runner._refresh_agent_cache_message_count = AsyncMock()
    runner._run_agent_deliver_first_response = AsyncMock(side_effect=lambda *args: finalize())
    runner._run_agent = AsyncMock(return_value={'final_response': 'done', 'messages': []})
    ctx = TurnContext(source=source, session_key='s', session_id='session')
    ctx._status_thread_metadata, ctx.history, ctx.context_prompt, ctx._interrupt_depth = A, [], '', 0
    await runner._run_agent_queued_followup(ctx, obj, 'continue', None, 'first', {'messages': []}, None)
    await asyncio.gather(*obj._background_tasks)
    assert obj._bot.send_chat_action.await_count == 1
    assert not obj._typing_paused


@pytest.mark.asyncio
async def test_retired_adapter_uses_live_profile_gate_and_retires_waiter():
    old, live, primary = adapter(), adapter(), adapter()
    old._bot, old._owner_profile = None, 'secondary'
    profiles = {}
    old.gateway_runner = SimpleNamespace(adapters={old.platform: primary},
        _adapters_for_profile=lambda profile: profiles.get(profile, {}))
    await old.send_typing(CHAT, A)
    profiles['secondary'] = {old.platform: live}
    old.config.typing_indicator = False
    await old.send_typing(CHAT, A)
    old.config.typing_indicator = True
    _, _, finalize = stream(old)
    finalize()
    await old.send_typing(CHAT, A)
    await old.send_typing(CHAT, B)
    assert live._bot.send_chat_action.await_count == 1
    await live.send_typing(CHAT, B)
    assert not primary._bot.send_chat_action.await_count
    assert [c.kwargs['message_thread_id'] for c in live._bot.send_chat_action.await_args_list] == [22]
    await old._stop_typing_refresh(CHAT, metadata=B)
    assert not live._telegram_typing_waiters


@pytest.mark.asyncio
async def test_live_replacement_obeys_old_and_new_cooldowns():
    old, live = adapter(), adapter()
    old._bot = None
    old.gateway_runner = SimpleNamespace(_adapters_for_profile=lambda p: {old.platform: live})
    old._record_typing_cooldown(CHAT, TimeoutError())
    live._record_typing_cooldown('1234', TimeoutError())
    for chat in (CHAT, '1234', '5678'):
        await old.send_typing(chat, A)
    assert [str(c.kwargs['chat_id']) for c in live._bot.send_chat_action.await_args_list] == ['5678']


@pytest.mark.asyncio
async def test_retry_after_does_not_fall_back_to_another_request():
    obj = adapter()
    error = RuntimeError('Too many requests')
    error.retry_after = 45
    obj._bot.send_chat_action.side_effect = [error, True]
    await obj.send_typing('123', {**A, 'telegram_dm_topic_reply_fallback': True})
    await obj.send_typing('123', B)
    assert obj._bot.send_chat_action.await_count == 1
    assert obj._telegram_typing_cooldown_until['123'] > asyncio.get_running_loop().time() + 40


@pytest.mark.parametrize('reason', ['timeout', 'resolved', 'notify_failed'])
def test_prompt_only_suspends_its_topic_until_settlement(monkeypatch, reason):
    from approval import gate
    from approval.gateway_wait import _ApprovalEntry
    from tests.gateway.test_exec_approval_timeout_notice import _runner, SESSION, APPROVAL

    obj = adapter()
    obj.send_exec_approval = AsyncMock(return_value=SendResult(success=True, message_id='1'))
    obj.edit_message = AsyncMock(return_value=SendResult(success=True))
    entry = _ApprovalEntry(dict(APPROVAL))
    monkeypatch.setitem(gate._gateway_queues, SESSION, [entry])
    runner = _runner(obj)
    runner._ctx._status_chat_id, runner._ctx._status_thread_metadata = CHAT, A
    runner._approval_notify_sync(dict(entry.data))
    asyncio.run(obj.send_typing(CHAT, B))
    assert obj._bot.send_chat_action.await_count == 1
    assert obj._typing_paused
    for callback in [entry.settle, *entry.observers]:
        if callback:
            callback(reason)
    assert not obj._typing_paused


def test_clarify_timeout_releases_typing():
    from tests.gateway.test_clarify_card_retire_on_timeout import _run_clarify

    obj = adapter()
    obj.send_clarify = AsyncMock(return_value=SendResult(success=True, message_id='1'))
    obj.retire_clarify_card = AsyncMock()
    reply, _ = _run_clarify(obj)
    assert reply['outcome'] == 'timed_out'
    assert not obj._typing_paused


@pytest.mark.asyncio
async def test_replacement_inherits_spent_draft_budget():
    from plugins.platforms.telegram.telegram_draft_budget import claim_ai_action

    old, live = adapter(), adapter()
    for _ in range(10):
        assert not claim_ai_action(old, CHAT)
        assert not claim_ai_action(live, CHAT)
    old._bot = None
    old.gateway_runner = SimpleNamespace(_adapters_for_profile=lambda p: {old.platform: live})
    await old.send_typing(CHAT, A)
    await live.send_typing(CHAT, B)
    assert not live._bot.send_chat_action.await_count


@pytest.mark.asyncio
async def test_interrupt_releases_waiter_and_final_send_does_not_restart_it():
    obj = adapter()
    stop = asyncio.Event()
    started = asyncio.Event()

    async def action(**kwargs):
        started.set()
        return True

    obj._bot.send_chat_action.side_effect = action
    task = asyncio.create_task(obj._keep_typing(CHAT, metadata=A, stop_event=stop))
    await asyncio.wait_for(started.wait(), 2)
    stop.set()
    await asyncio.wait_for(task, 2)
    obj._bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=17))
    obj._rich_messages_enabled = False
    assert (await obj.send(CHAT, 'done', metadata={**A, 'notify': True})).success
    assert not obj._telegram_typing_waiters
    assert not obj._telegram_typing_retrigger_tasks
    assert obj._bot.send_chat_action.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('stopped, expected', [(A, []), (B, [11])])
async def test_stop_before_scheduled_rearm_only_retires_its_own_topic(stopped, expected):
    obj = adapter()
    await obj._retrigger_typing(CHAT, A)
    await obj.stop_typing(CHAT, metadata=stopped)
    await asyncio.gather(*obj._background_tasks, return_exceptions=True)
    assert [c.kwargs['message_thread_id'] for c in obj._bot.send_chat_action.await_args_list] == expected


@pytest.mark.asyncio
async def test_two_groups_rotate_independently(monkeypatch):
    from tests.gateway.test_telegram_typing_fair_admission import Clock
    from plugins.platforms.telegram import telegram_typing_gate as gate, telegram_draft_budget as budget

    obj, clock = adapter(), Clock()
    monkeypatch.setattr(gate, 'asyncio', clock)
    monkeypatch.setattr(budget, 'asyncio', clock)
    for _ in range(16):
        for chat in (CHAT, '-1007654321'):
            for topic in (A, B):
                await obj.send_typing(chat, topic)
        clock.now += 0.5
    for chat in (CHAT, '-1007654321'):
        assert [c.kwargs['message_thread_id'] for c in obj._bot.send_chat_action.await_args_list
                if str(c.kwargs['chat_id']) == chat] == [11, 22, 11, 22]


@pytest.mark.asyncio
async def test_live_first_after_reconnect_shares_the_profile_budget():
    from plugins.platforms.telegram.telegram_draft_budget import claim_ai_action

    old, live, other = adapter(), adapter(), adapter()
    runner = SimpleNamespace()
    for obj in (old, live, other):
        obj.gateway_runner = runner
    old._owner_profile = live._owner_profile = 'second'
    other._owner_profile = 'primary'
    for _ in range(20):
        assert not claim_ai_action(old, CHAT)
    old._bot = None
    await live.send_typing(CHAT, A)
    await other.send_typing(CHAT, A)
    assert not live._bot.send_chat_action.await_count
    assert other._bot.send_chat_action.await_count == 1


@pytest.mark.asyncio
async def test_late_success_cannot_clear_newer_retry_after(monkeypatch):
    from tests.gateway.test_telegram_typing_fair_admission import Clock
    from plugins.platforms.telegram import telegram_typing_gate as gate

    obj, clock = adapter(), Clock()
    monkeypatch.setattr(gate, 'asyncio', clock)
    entered, release = asyncio.Event(), asyncio.Event()

    async def action(**kw):
        if kw['message_thread_id'] == 11:
            entered.set()
            await release.wait()
        else:
            error = RuntimeError('retry')
            error.retry_after = 50
            raise error

    obj._bot.send_chat_action.side_effect = action
    first = asyncio.create_task(obj.send_typing(CHAT, A))
    await asyncio.wait_for(entered.wait(), 2)
    await obj.send_typing(CHAT, B)
    await obj.send_typing(CHAT, {'thread_id': '33'})
    clock.now += 1
    await obj.send_typing(CHAT, B)
    release.set()
    await first
    clock.now += 5
    await obj.send_typing(CHAT, B)
    assert obj._bot.send_chat_action.await_count == 2


@pytest.mark.parametrize('first', [0, 1])
def test_overlapping_approvals_hold_until_both_settle(monkeypatch, first):
    from approval import gate
    from approval.gateway_wait import _ApprovalEntry
    from tests.gateway.test_exec_approval_timeout_notice import _runner, SESSION, APPROVAL

    obj = adapter()
    obj.send_exec_approval = AsyncMock(return_value=SendResult(success=True, message_id='1'))
    entries = [_ApprovalEntry(dict(APPROVAL)) for _ in range(2)]
    monkeypatch.setitem(gate._gateway_queues, SESSION, entries)
    runner = _runner(obj)
    runner._ctx._status_chat_id, runner._ctx._status_thread_metadata = CHAT, A
    for entry in entries:
        runner._approval_notify_sync(dict(entry.data))
    for i in (first, 1 - first):
        for callback in entries[i].observers:
            callback('resolved')
        asyncio.run(obj.send_typing(CHAT, A))
        assert obj._bot.send_chat_action.await_count == int(i != first)


def test_clarify_releases_original_adapter_after_reconnect(monkeypatch):
    from tests.gateway.test_exec_approval_timeout_notice import _runner

    old, live = adapter(), adapter()
    runner = _runner(old)
    runner._ctx.stream_consumer_holder = [None]
    runner._close_native_stream_boundary = lambda *a, **k: None
    old.send_clarify = AsyncMock(return_value=SendResult(success=True, message_id='1'))
    live.retire_clarify_card = AsyncMock()

    def swap(*args, **kwargs):
        runner._ctx._status_adapter = live
        return 'timeout', False

    monkeypatch.setattr('gateway.run_turn_runner_clarify_delivery._clarify_send_then_wait', swap)
    runner._ask_clarify_question('question', ['a', 'b'], False)
    assert not old._typing_paused


@pytest.mark.asyncio
async def test_interrupted_followup_restarts_only_an_authorized_loop(monkeypatch):
    from gateway.platforms.event import MessageEvent
    from plugins.platforms.telegram import telegram_typing_gate as gate

    obj = adapter()
    runner, source, _ = stream(obj)
    runner._delivery_adapter_for = lambda source: obj
    runner._refresh_agent_cache_message_count = AsyncMock()
    ctx = TurnContext(source=source, session_key='s', session_id='session')
    ctx._status_thread_metadata, ctx.history, ctx.context_prompt, ctx._interrupt_depth = A, [], '', 0
    guard = obj._active_sessions['s'] = asyncio.Event()
    task = obj._start_typing_refresh(MessageEvent(source=source, text='start'), guard, A)
    guard.set()
    await asyncio.wait_for(task, 2)
    monkeypatch.setattr(gate, 'TYPING_CHAT_MIN_INTERVAL_SECS', 0)
    repeated = asyncio.Event()

    async def action(**kw):
        if obj._bot.send_chat_action.await_count >= 2:
            repeated.set()

    async def followup(**kw):
        await asyncio.wait_for(repeated.wait(), 2)
        return {'messages': [], 'final_response': 'done'}

    runner._run_agent = followup
    obj._bot.send_chat_action.side_effect = action
    await runner._run_agent_queued_followup(ctx, obj, 'continue', None, '', {'interrupted': True}, None)
    assert not obj._telegram_typing_waiters


@pytest.mark.asyncio
async def test_progress_sender_does_not_wait_for_action_ack():
    from gateway.run_turn_progress import GatewayTurnProgressMixin

    obj = adapter()
    started, release = asyncio.Event(), asyncio.Event()

    async def slow(**kwargs):
        started.set()
        await release.wait()

    obj._bot.send_chat_action.side_effect = slow
    ctx = SimpleNamespace(_run_still_current=lambda: True, source=stream(obj)[1],
                          event_message_id='1', _progress_metadata=A)
    restore = asyncio.create_task(GatewayTurnProgressMixin._progress_restore_typing(
        SimpleNamespace(_ctx=ctx), SimpleNamespace(adapter=obj)))
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert restore.done()
    finally:
        release.set()
        await restore
        await asyncio.gather(*obj._background_tasks)


@pytest.mark.asyncio
async def test_proxy_stream_does_not_wait_for_action_ack(monkeypatch):
    from tests.gateway.test_proxy_mode import _FakeSession, _FakeSSEResponse, _make_runner, _patch_aiohttp

    obj, runner = adapter(), _make_runner()
    source = stream(obj)[1]
    runner._delivery_adapter_for = lambda source: obj
    runner._get_proxy_url = lambda: 'http://proxy.invalid'
    runner._proxy_stream_consumer = lambda *args: None
    runner._run_still_current_fn = lambda *args: lambda: True
    monkeypatch.setenv('GATEWAY_PROXY_KEY', 'fixture')
    release = asyncio.Event()

    async def slow(**kwargs):
        await release.wait()

    obj._bot.send_chat_action.side_effect = slow
    session = _FakeSession(_FakeSSEResponse(sse_chunks=[
        'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n']))
    try:
        with _patch_aiohttp(session):
            result = await asyncio.wait_for(runner._run_agent_via_proxy('hi', '', [], source, 'session'), 2)
        assert result['final_response'] == 'ok'
    finally:
        release.set()
        await asyncio.gather(*obj._background_tasks)
    assert obj._bot.send_chat_action.await_count == 1
