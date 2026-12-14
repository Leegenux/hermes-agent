def test_gateway_stop_with_no_processes_still_sends_stop(gateway, capsys):
    from hermes_cli.cli_commands_session_tools import _stop_background_work
    from tests.hermes_cli.test_gateway_tools import SID
    _agent, client = gateway
    client.processes = []
    _stop_background_work()
    assert ('process.stop', {'session_id': SID}) in client.calls
    assert 'No running background processes.' in capsys.readouterr().out


from tests.hermes_cli.test_gateway_tools import gateway
