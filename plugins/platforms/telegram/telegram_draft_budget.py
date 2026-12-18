"""One per-chat budget for Telegram draft frames and typing actions.

Telegram meters ``sendMessageDraft`` and ``sendChatAction`` together, per peer: at most 20 calls in
5 seconds and 40 in 30 seconds (https://core.telegram.org/api/bots/ai). A draft frame or typing
tick that would exceed either window is skipped locally instead of being sent into a FLOOD_WAIT:
a skipped frame is superseded by the next one (or the final send), a skipped typing tick by the
draft itself. The slot is claimed before the request goes out, so concurrent topics of one chat
cannot spend the same slot twice. Ported from @Rinta13795's #133842.
"""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Any

from plugins.platforms.telegram.telegram_ids import normalize_telegram_chat_id

_WINDOWS = ((5.0, 20), (30.0, 40))  # (seconds, max calls) per peer
_LONGEST = max(seconds for seconds, _ in _WINDOWS)


def peer_state(adapter: Any, name: str) -> dict:
    """Adapters in the same gateway profile share limits even if the new bot sends first."""
    local = adapter.__dict__.setdefault(name, {})
    runner = getattr(adapter, 'gateway_runner', None)
    if not hasattr(runner, '__dict__'):
        return local
    profiles = runner.__dict__.setdefault('_telegram_peer_limits', {})
    state = profiles.setdefault((getattr(adapter, '_owner_profile', None), name), local)
    adapter.__dict__[name] = state
    return state


def transfer_ai_actions(retired: Any, live: Any, chat_id: Any) -> None:
    """Carry outstanding reservations across a same-profile handoff, once per peer."""
    key = str(normalize_telegram_chat_id(chat_id))
    old = retired.__dict__.get('_telegram_ai_action_calls', {})
    calls = peer_state(live, '_telegram_ai_action_calls')
    if old is calls:
        return
    previous = old.pop(key, None)
    if previous:
        # Both histories use the gateway loop's monotonic clock. Only the most
        # recent 40 calls can influence either sliding window.
        calls[key] = deque(sorted([*previous, *calls.get(key, ())])[-max(n for _, n in _WINDOWS):])


def claim_ai_action(adapter: Any, chat_id: Any) -> float:
    """Reserve one draft/typing request for ``chat_id``: ``0.0`` when claimed, else the seconds
    until a slot frees (nothing is reserved then)."""
    calls_by_chat: dict[str, deque] = peer_state(adapter, '_telegram_ai_action_calls')
    key = str(normalize_telegram_chat_id(chat_id))
    now = asyncio.get_running_loop().time()
    calls = calls_by_chat.setdefault(key, deque())
    while calls and now - calls[0] >= _LONGEST:
        calls.popleft()
    delay = max((calls[-limit] + seconds - now for seconds, limit in _WINDOWS if len(calls) >= limit),
                default=0.0)
    if delay > 0:
        return delay
    calls.append(now)
    for stale in [k for k, q in calls_by_chat.items() if not q or now - q[-1] >= _LONGEST]:
        del calls_by_chat[stale]  # bounded dict
    return 0.0
