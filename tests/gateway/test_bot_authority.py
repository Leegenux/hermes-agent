"""Bot relay uses the ordinary daemon's durable FIFO, not an attached viewer."""
from pathlib import Path
import sys

from tests.gateway.fixtures.automation_env import automation_env, run_peer


def test_bot_delivery_busy_retry_keeps_exact_target(tmp_path):
    root = Path(__file__).resolve().parents[2]
    env = automation_env(root, tmp_path, tmp_path / 'probe-home')
    proc = run_peer([sys.executable, str(root / 'tests/gateway/fixtures/bot_authority_peer.py'),
                     str(tmp_path)], cwd=root, env=env, timeout=150)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    print(proc.stdout)
