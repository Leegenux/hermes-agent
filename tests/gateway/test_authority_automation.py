"""Completion producers must commit to the same FIFO as human input."""
from pathlib import Path
import sys

from tests.gateway.fixtures.automation_env import automation_env, run_peer


def _probe(tmp_path, mode):
    root = Path(__file__).resolve().parents[2]
    env = automation_env(root, tmp_path, tmp_path / 'probe-home')
    result = run_peer([sys.executable, str(root / 'tests/gateway/fixtures/automation_peer.py'),
                       str(tmp_path), mode], env=env, cwd=root, timeout=200)
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout)


def test_terminal_completion_commits_while_ordinary_daemon_model_is_held(tmp_path):
    _probe(tmp_path, 'terminal')


def test_heartbeat_timer_commits_while_ordinary_daemon_model_is_held(tmp_path):
    _probe(tmp_path, 'heartbeat')
