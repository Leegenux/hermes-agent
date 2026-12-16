import threading
from types import SimpleNamespace


def test_explicit_close_stops_tree_but_interrupt_and_missing_close_do_not(tmp_path, monkeypatch):
    from agent.agent_init_session import stand_in_interface
    from hermes_state import SessionDB
    from tools.delegate_tool_collab import ensure_tree, tree
    from tui_gateway import server

    path = str(tmp_path / 'state.db')
    db = SessionDB(db_path=tmp_path / 'state.db')
    for sid in ('chat', 'other'):
        db.create_session(sid, 'cli')
        ensure_tree(path, sid, str(tmp_path))
    agent = SimpleNamespace(session_id='chat', persistence=stand_in_interface(db))
    session = {'agent': agent, 'session_key': 'chat', 'history_lock': threading.Lock(),
               'running': True, 'last_active': 0, 'profile_home': str(tmp_path)}
    monkeypatch.setitem(server._sessions, 'runtime-chat', session)
    monkeypatch.setattr(server, '_tts_stream_stop', lambda: None)
    monkeypatch.setattr(server, '_note_user_input', lambda session: None)
    monkeypatch.setattr(server, '_session_uses_compute_host', lambda session: False)
    monkeypatch.setattr(server, '_interrupt_session_turn', lambda *args, **kwargs: None)
    monkeypatch.setattr(server, '_retire_turn_marker', lambda *args: None)
    monkeypatch.setattr(server, '_resume_wake_after_interrupt', lambda: None)
    monkeypatch.setattr(server, '_teardown_popped_session', lambda session, **kw: session is not None)
    interrupted = server._methods['session.interrupt']('i', {'session_id': 'runtime-chat'})
    assert interrupted['result']['status'] == 'interrupted'
    assert tree(path, 'chat')['state'] == 'active'
    missing = server._methods['session.close']('missing', {'session_id': 'not-found'})
    assert missing['result']['closed'] is False
    assert tree(path, 'chat')['state'] == 'active'
    closed = server._methods['session.close']('c', {'session_id': 'runtime-chat'})
    assert closed['result'] == {'closed': True, 'messages': []}
    assert tree(path, 'chat')['state'] == 'stopped'
    assert tree(path, 'other')['state'] == 'active'
    db.close()
