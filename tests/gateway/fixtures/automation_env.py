"""Keep both levels of the automation probes on the temporary profile."""
import os
import subprocess

from hermes_cli._subprocess_compat import bounded_probe_run
from tests.gateway.fixtures.local_recovery_probe import child_env


def automation_env(root, user, home):
    env = child_env()
    if 'TIRITH_ENABLED' in os.environ:
        env['TIRITH_ENABLED'] = os.environ['TIRITH_ENABLED']
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
               PYTHONPATH=str(root), PYTHONUTF8='1', HERMES_DISABLE_LAZY_INSTALLS='1')
    return env


def run_peer(argv, *, cwd, env, timeout):
    # The peer's finally cannot run if its own deadline expires. The outer test
    # owns the Windows job or POSIX process group, including any nested daemons.
    result = bounded_probe_run(argv, cwd=cwd, env=env, timeout=timeout, raise_on_spawn_failure=True)
    if result is None:
        raise subprocess.TimeoutExpired(argv, timeout)
    return result
