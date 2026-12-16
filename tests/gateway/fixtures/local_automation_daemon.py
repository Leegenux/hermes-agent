"""Crash barrier after real automation commit, before producer ACK/first claim."""
import json
import os
from pathlib import Path
import runpy
import threading

from gateway.session_authority import SessionAuthority

original = SessionAuthority._admitted


def admitted(self, ref, event, row):
    # tracked_write calls this synchronously on the owner loop after commit, before
    # publishing the receipt or scheduling a drain. Only the peer's kill releases it.
    if row['principal_id'].startswith('automation:') and row['status'] == 'queued':
        ready = Path(os.environ['HERMES_HOME']) / 'before-first-claim.json'
        pending = ready.with_suffix('.tmp')
        pending.write_text(json.dumps([os.getpid(), row['admission_id']]))
        pending.replace(ready)
        threading.Event().wait()
    return original(self, ref, event, row)


SessionAuthority._admitted = admitted
runpy.run_module('gateway.run', run_name='__main__')
