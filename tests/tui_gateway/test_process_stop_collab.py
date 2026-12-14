from types import SimpleNamespace


def test_legacy_process_stop_only_stops_requested_collaboration_tree(tmp_path, monkeypatch):
    from agent.agent_init_session import stand_in_interface
    from hermes_state import SessionDB
    from tools.delegate_tool_collab import ensure_tree, tree
    from tools.process_registry import process_registry
    from tui_gateway import server

    path = str(tmp_path / 'state.db')
    db = SessionDB(db_path=tmp_path / 'state.db')
    for sid in ('chat', 'other'):
        db.create_session(sid, 'cli')
        ensure_tree(path, sid, str(tmp_path))
    agent = SimpleNamespace(session_id='chat', persistence=stand_in_interface(db))
    monkeypatch.setattr(server, '_sess', lambda params, rid: ({'agent': agent, 'session_key': 'chat'}, None) if params.get('session_id') == 'chat' else (None, server._err(rid, 4044, 'not found')))
    monkeypatch.setattr(process_registry, 'kill_all', lambda **kw: 0)
    bad = server._methods['process.stop']('bad', {'session_id': 'missing'})
    assert 'error' in bad
    assert tree(path, 'chat')['state'] == 'active'
    reply = server._methods['process.stop']('stop', {'session_id': 'chat'})
    assert reply['result']['killed'] == 0
    assert tree(path, 'chat')['state'] == 'stopped'
    assert tree(path, 'other')['state'] == 'active'
    db.close()
