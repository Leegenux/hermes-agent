"""Local automation belongs to the owner, never an attached client."""
import json
from pathlib import Path
import subprocess
import sys

import psutil
import pytest

from tests.gateway.fixtures.automation_env import automation_env, run_peer


def _probe(tmp_path, source):
    root = Path(__file__).resolve().parents[2]
    env = automation_env(root, tmp_path, tmp_path / 'probe-home')
    result = run_peer([sys.executable, str(root / 'tests/gateway/fixtures/local_automation_peer.py'),
                       str(tmp_path), source], cwd=root, env=env, timeout=150)
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout)


@pytest.mark.parametrize('source', ['cli', 'tui', 'gui'])
def test_local_completion_without_an_observer_resumes_the_parent(tmp_path, source):
    _probe(tmp_path, source)  # a process exit runs one turn with no viewer; the next turn sees it


def test_local_watch_match_without_an_observer_is_a_note(tmp_path):
    _probe(tmp_path, 'watch')


def test_local_completion_survives_owner_kill_without_duplicate(tmp_path):
    _probe(tmp_path, 'restart')


def test_peer_timeout_reaps_daemon_and_its_child(tmp_path):
    # Detached stdio makes the test independent of whether communicate() waits for pipe EOF.
    root = Path(__file__).resolve().parents[2]
    env = automation_env(root, tmp_path, tmp_path / 'probe-home')
    tree = '''
import json, os, subprocess, sys, time
from pathlib import Path
level = int(sys.argv[1])
Path(f'pid-{level}').write_text(str(os.getpid()))
if level:
    subprocess.Popen([sys.executable, __file__, str(level-1)], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
else:
    Path('ready.json').write_text(json.dumps([int(Path(f'pid-{i}').read_text()) for i in range(3)]))
time.sleep(30)
'''
    script = tmp_path / 'tree.py'
    script.write_text(tree)
    with pytest.raises(subprocess.TimeoutExpired):
        run_peer([sys.executable, str(script), '2'], cwd=tmp_path, env=env, timeout=5)
    pids = json.loads((tmp_path / 'ready.json').read_text())
    assert len(set(pids)) == 3
    survivors = []
    try:
        for pid in pids:
            try:
                process = psutil.Process(pid)
                if process.status() != psutil.STATUS_ZOMBIE and str(script) in process.cmdline():
                    survivors.append(process)
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(survivors, timeout=2)
        assert not alive, [p.pid for p in alive]
    finally:
        for process in survivors:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(survivors, timeout=3)
