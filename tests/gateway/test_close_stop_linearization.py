import asyncio

import pytest

from tests.gateway.test_session_end_delegations import _owner, _open, _call, _dispatch


@pytest.mark.asyncio
async def test_reattach_cannot_be_overwritten_by_old_close(tmp_path, monkeypatch):
    db, authority = await _owner(tmp_path, monkeypatch)
    viewer, subscription = await _open(db, authority, tmp_path, 'chat')
    other, _ = await _open(db, authority, tmp_path, 'other')
    original = authority.record_collab_stop
    attached = False

    async def reattach_during_stop(sid, **kw):
        nonlocal attached
        await _call(other, 'session.resume', session_id='chat')
        attached = True
        return await original(sid, **kw)

    monkeypatch.setattr(authority, 'record_collab_stop', reattach_during_stop)
    await _call(viewer, 'session.detach', session_id='chat', subscription_id=subscription, end_reason='cli_close')
    if not attached:
        await _call(other, 'session.resume', session_id='chat')
    assert 'chat' not in authority.pending_closes
    result = _dispatch(authority.sessions['chat'].route, 'chat')
    assert result.get('error') != 'session_closed'
