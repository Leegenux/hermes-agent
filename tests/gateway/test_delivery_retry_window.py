"""Bounded runtime retries must outlast two network failures without requiring reboot."""
import sqlite3
from contextlib import closing, contextmanager

import pytest

from gateway import delivery_ledger as dl
from persistence_assembly import profile_scope


@pytest.fixture
def ledger_path(tmp_path, monkeypatch):
    scope = profile_scope(home=tmp_path)
    monkeypatch.setattr(dl, "_scope", lambda: scope)
    monkeypatch.setattr(dl, "_owner_stamp", lambda: (12345, 67890))
    return tmp_path / "state.db"


@contextmanager
def _ledger_connection(path):
    with closing(sqlite3.connect(path)) as conn, conn:
        yield conn


def _failed(ledger_path, oid, *, attempts=2, created=1000.0, updated=1000.0,
            error="httpx.ConnectError: ", profile="default"):
    dl.record_obligation(
        obligation_id=oid, session_key=f"agent:{profile}:telegram:dm:123",
        platform="telegram", chat_id="123", thread_id="57", content="stored answer",
        adapter_profile=profile,
    )
    dl.mark_failed(oid, error)
    with _ledger_connection(ledger_path) as conn:
        conn.execute(
            "UPDATE delivery_obligations SET attempts=?,created_at=?,updated_at=? WHERE obligation_id=?",
            (attempts, created, updated, oid),
        )


@pytest.mark.parametrize("error", ["httpx.ConnectError: ", "httpx.ReadError: ", "HTTP 503"])
def test_network_failure_after_two_attempts_is_scheduled_and_delivered(ledger_path, error):
    _failed(ledger_path, "reply", error=error)
    pending = dl.pending_retries(now=1119.0)
    assert pending == [{"platform": "telegram", "profile": "default", "not_before": 1120.0}]
    assert dl.sweep_failed_for_runtime("telegram", now=1119.0) == []
    claimed = dl.sweep_failed_for_runtime("telegram", now=1120.0)
    assert len(claimed) == 1
    assert claimed[0]["content"] == "stored answer"
    assert claimed[0]["attempts"] == 3
    assert claimed[0]["needs_marker"] is True
    dl.mark_delivered("reply")
    assert dl.sweep_failed_for_runtime("telegram", now=1121.0) == []


def test_twentieth_attempt_is_reserved_for_restart(ledger_path, monkeypatch):
    _failed(ledger_path, "last", attempts=19)
    assert dl.pending_retries(now=1120.0) == []
    assert dl.sweep_failed_for_runtime("telegram", now=1120.0) == []
    with _ledger_connection(ledger_path) as conn:
        assert conn.execute(
            "SELECT state,attempts FROM delivery_obligations WHERE obligation_id='last'"
        ).fetchone() == ("failed", 19)
        conn.execute("UPDATE delivery_obligations SET owner_pid=999999999 WHERE obligation_id='last'")
    monkeypatch.setattr(dl, "_owner_alive", lambda *_: False)
    claimed = dl.sweep_recoverable(now=1120.0)
    assert len(claimed) == 1
    assert claimed[0]["attempts"] == 20
    assert claimed[0]["content"] == "stored answer"
    assert claimed[0]["needs_marker"] is True


def test_runtime_window_expires_without_bypassing_dead_targets_profiles_or_flood_wait(ledger_path):
    _failed(ledger_path, "old", attempts=0, created=-801.0)
    _failed(ledger_path, "blocked", attempts=0, error="Forbidden: bot was blocked by the user")
    _failed(ledger_path, "foreign", attempts=0, profile="other")
    _failed(ledger_path, "flood", attempts=0, created=-801.0, error="flood_control:3600")
    assert sorted(dl.pending_retries(now=1000.0), key=lambda row: row["profile"]) == [
        {"platform": "telegram", "profile": "default", "not_before": 4600.0},
        {"platform": "telegram", "profile": "other", "not_before": 1030.0},
    ]
    assert dl.sweep_failed_for_runtime("telegram", now=1000.0) == []
    with _ledger_connection(ledger_path) as conn:
        states = dict(conn.execute("SELECT obligation_id,state FROM delivery_obligations"))
    assert states == {"old": "failed", "blocked": "failed", "foreign": "failed", "flood": "failed"}
    assert dl.sweep_failed_for_runtime("telegram", now=4600.0)[0]["obligation_id"] == "flood"


def test_runtime_age_limit_preserves_boot_recovery(ledger_path, monkeypatch):
    _failed(ledger_path, "paused", created=1000.0)
    now = 1000.0 + 30 * 60 + 1
    assert dl.pending_retries(now=now) == []
    assert dl.sweep_failed_for_runtime("telegram", now=now) == []
    with _ledger_connection(ledger_path) as conn:
        assert conn.execute(
            "SELECT state FROM delivery_obligations WHERE obligation_id='paused'"
        ).fetchone() == ("failed",)
        conn.execute("UPDATE delivery_obligations SET owner_pid=999999999 WHERE obligation_id='paused'")
    monkeypatch.setattr(dl, "_owner_alive", lambda *_: False)
    claimed = dl.sweep_recoverable(now=now)
    assert len(claimed) == 1
    assert claimed[0]["obligation_id"] == "paused"
