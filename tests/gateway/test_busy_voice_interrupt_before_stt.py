"""A busy voice note interrupts the running turn (and gets its busy ack) before STT finishes.

Interrupt mode used to await the clip's whole transcription before ``agent.interrupt()`` and the
ack, so a long voice note left the running turn going for as long as STT took (#143961). Every
interrupt entry point must signal at once and leave the clip, still queued with its audio, to the
follow-up turn, which transcribes it exactly once.
"""
import asyncio
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource


class _Agent:
    def __init__(self):
        self.interrupts = []

    def interrupt(self, message=None, **_):
        self.interrupts.append(message)

    def get_activity_summary(self):
        return {}


class _Adapter:
    def __init__(self):
        self._pending_messages, self._active_sessions, self.sent = {}, {}, []

    async def _send_with_retry(self, *, chat_id, content, **_):
        self.sent.append(content)


async def _interrupt_via(route, runner, event, source, adapter, agent, key):
    if route == "busy_handler":
        runner._queue_or_replace_pending_event(key, event)  # the busy handler queues before it acks
        outcome = runner._BusySteerOutcome("interrupt", False, False, False, False)
        await runner._busy_interrupt_and_ack(event, key, adapter, runner._session_state(key), agent, outcome)
    elif route == "priority":
        await runner._hm_busy_interrupt(event, source, agent, key)
    else:  # the running turn's interrupt monitor, for a voice note the adapter queued
        adapter._pending_messages[key] = event
        await runner._run_agent_fire_pending_interrupt(
            adapter, agent, source, key, asyncio.Event(), [None], log_context="Voice-interrupt", log=lambda: None)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["busy_handler", "priority", "monitor"])
async def test_busy_voice_note_interrupts_before_its_transcription_finishes(route, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "true")
    runner = GatewayRunner(config=GatewayConfig())
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id="u1", chat_type="dm")
    key = runner._session_key_for_source(source)
    adapter, agent = _Adapter(), _Agent()
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda _source: adapter)
    monkeypatch.setattr(runner, "_should_echo_stt_transcripts", lambda: False)
    runner._session_state(key).turn.agent = agent
    voice = tmp_path / "note.ogg"
    voice.write_bytes(b"OggS")
    event = MessageEvent(text="", message_type=MessageType.VOICE, source=source, message_id="v1",
                         media_urls=[str(voice)], media_types=["audio/ogg"])

    stt_calls, release = [], asyncio.Event()

    async def slow_clip(path, *_stt):  # a long voice note: STT holds until the test releases it
        stt_calls.append(path)
        await release.wait()
        return "stop that", f'"stop that"\n[User sent audio: {path}]'

    monkeypatch.setattr(runner, "_transcribe_one_clip", slow_clip)
    signal = asyncio.ensure_future(_interrupt_via(route, runner, event, source, adapter, agent, key))
    try:
        await asyncio.wait({signal}, timeout=2)
        assert agent.interrupts == [f"[User sent audio: {voice}]"], (
            f"interrupt waited for STT (calls={stt_calls}, interrupts={agent.interrupts})")
        if route == "busy_handler":
            assert adapter.sent, "the busy ack waited for STT"
    finally:
        release.set()
        await asyncio.wait_for(signal, timeout=5)

    # The follow-up still gets the transcript: the queued event kept its audio and the drain's
    # transcription runs STT once for it.
    assert adapter._pending_messages.get(key) is event
    text, transcripts = await runner._transcribe_and_echo_pending_voice(
        event, adapter, source, "", log_context="Voice-drain")
    assert transcripts == ["stop that"] and text.startswith('"stop that"')
    assert stt_calls == [str(voice)]


@pytest.mark.asyncio
@pytest.mark.parametrize('platform', [Platform.SLACK, Platform.TELEGRAM])
async def test_drained_voice_echo_uses_the_queued_messages_route(platform, tmp_path, monkeypatch):
    runner = GatewayRunner(config=GatewayConfig())
    monkeypatch.setattr(runner, '_should_echo_stt_transcripts', lambda: True)
    chat = 'C1' if platform == Platform.SLACK else '12345'
    route = dict(platform=platform, chat_id=chat, chat_type='dm', thread_id='77')
    previous = SessionSource(**route, user_id='U1', scope_id='T1', message_id='101')
    queued = SessionSource(**route, user_id='U2', scope_id='T2', message_id='102')
    key = runner._session_key_for_source(queued)
    voice = tmp_path / 'queued.ogg'
    voice.write_bytes(b'OggS')
    event = MessageEvent(text='', message_type=MessageType.VOICE, source=queued, message_id='103',
                         media_urls=[str(voice)], media_types=['audio/ogg'])
    adapter = _Adapter()
    adapter._pending_messages[key] = event
    adapter.get_pending_message = adapter._pending_messages.pop
    echoes = []

    async def transcribe(path, *_args):
        return 'queued speech', f'"queued speech"\n[User sent audio: {path}]'

    async def send(chat_id, content, *, metadata):
        echoes.append((chat_id, content, metadata))
        return SimpleNamespace(success=True)

    monkeypatch.setattr(runner, '_transcribe_one_clip', transcribe)
    adapter.send = send
    drained, text = await runner._run_agent_drain_pending({'interrupted': True}, adapter, previous, key)
    assert drained is event and 'queued speech' in text
    (destination, content, metadata), = echoes
    assert destination == chat and 'queued speech' in content and metadata['thread_id'] == '77'
    if platform == Platform.SLACK:
        assert metadata['slack_team_id'] == metadata['scope_id'] == 'T2'
        assert metadata['user_id'] == 'U2' and metadata['message_id'] == '103'
    else:
        assert metadata['direct_messages_topic_id'] == '77' and metadata['telegram_reply_to_message_id'] == '103'
