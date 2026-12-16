"""Fixtures for the SQLite backend's tests: a backend over two profile stores under the test's HERMES_HOME, with
the contract suites' two scopes, and a registry left empty after every test."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_constants import get_hermes_home
from persistence import ProfileScope
from persistence.sqlite import SQLiteBackend
from persistence.sqlite import _registry
from tests.contracts._scopes import profile_scope


@pytest.fixture
def scope_a() -> ProfileScope:
    return profile_scope("profile-a")


@pytest.fixture
def scope_b() -> ProfileScope:
    return profile_scope("profile-b")


def store_for(scope: ProfileScope) -> Path:
    """Where a test scope's store lives: a profile home under the test's HERMES_HOME."""
    return get_hermes_home() / "profiles" / scope.name / "state.db"


def profile_home(name: str) -> Path:
    """A created profile home under the test's HERMES_HOME (a writable open never creates a missing one)."""
    home = get_hermes_home() / "profiles" / name
    home.mkdir(parents=True, exist_ok=True)
    return home


@pytest.fixture
def backend(scope_a, scope_b):
    for scope in (scope_a, scope_b):
        profile_home(scope.name)
    instance = SQLiteBackend({scope.hermes_home_key: store_for(scope) for scope in (scope_a, scope_b)})
    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture(autouse=True)
def _empty_registry():
    yield
    _registry.close_all()


@pytest.fixture
def generation_swap(monkeypatch):
    """Expose two real SQLite files under one registry key on Windows.

    Windows denies replacement of an open database. Open the first file in a
    separate directory so its writer and sidecars stay alive until release.
    Switch only the path lookups, leaving retirement and write fencing to SQLiteBackend.
    POSIX tests continue to replace the open file directly.
    """
    import os
    import shutil
    from persistence.sqlite import _holder

    def prepare(path):
        path = path.resolve()
        if os.name != "nt":
            return None
        first = path.parent / "first-generation" / path.name
        first.parent.mkdir()
        if path.exists():
            shutil.copy2(path, first)
        original_open = _registry._open_holder
        identity = _registry._stat_db_file_identity
        monkeypatch.setattr(_registry, "_open_holder", lambda p: original_open(first if p == path else p))
        monkeypatch.setattr(_registry, "_stat_db_file_identity", lambda p: identity(first if p == path else p))

        def switch(donor=None):
            if donor is None:
                shutil.copy2(first, path)
            else:
                donor.replace(path)
            assert identity(first) and identity(path) and identity(first) != identity(path)
            monkeypatch.setattr(_registry, "_open_holder", original_open)
            monkeypatch.setattr(_registry, "_stat_db_file_identity", identity)
            # A stat of the original name now sees the new inode. The old
            # connection still owns its original WAL and SHM handles.
            monkeypatch.setattr(_holder, "_stat_db_file_identity", lambda p: identity(path if p == first else p))

        return switch

    return prepare
