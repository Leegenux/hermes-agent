"""The engine tests share the dry-run tests' fixtures: a temp ``HERMES_HOME`` and the standard-root pin."""

import os
import stat
from pathlib import Path

import pytest

from tests.hermes_cli.test_gateway_migrate_backends_apply import (  # the fixtures, imported for pytest
    _standard_root,
    home,
)


@pytest.fixture
def creation_mode(monkeypatch):
    """Check real POSIX bits, or the mode requested at creation on Windows (not an ACL check)."""
    if os.name != "nt":
        return lambda path: stat.S_IMODE(os.stat(path).st_mode)

    modes = {}
    real_open, real_replace = os.open, os.replace

    def create(path, flags, mode=0o777, **kwargs):
        fd = real_open(path, flags, mode, **kwargs)
        if flags & os.O_CREAT and flags & os.O_EXCL:
            modes[Path(path)] = mode
        return fd

    def replace(src, dst, **kwargs):
        real_replace(src, dst, **kwargs)
        modes[Path(dst)] = modes.pop(Path(src), None)

    monkeypatch.setattr(os, "open", create)
    monkeypatch.setattr(os, "replace", replace)

    def requested(path):
        assert Path(path).is_file()
        return modes[Path(path)]

    return requested
