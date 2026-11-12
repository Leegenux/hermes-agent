"""Same-tree addressed messages between a root agent and its delegation tree.

This is a thin control plane over the existing delegation lifecycle:

* a live target gets an append-only next-step inbox entry, drained by the normal
  conversation loop as a standalone ``role:user`` row;
* a finished target is rebuilt by ``delegate_task(action='continue')`` on its own
  ``subagent_id``/``session_id``.

There is no resident agent, scheduler, second registry, or durable inbox here.
An ``accepted`` result is admission only; ``delivered`` is recorded only when the
message is materialized into the target's conversation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_MESSAGE_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_LEDGER_CAP = 1024
_INBOX_ATTR = "_delegate_inbox"
_INBOX_LOCK_ATTR = "_delegate_inbox_lock"
_REOPEN_ATTR = "_delegate_inbox_reopens"
_MAX_REOPENS = 4

_LEDGER_LOCK = threading.RLock()
_LEDGER: OrderedDict[str, dict[str, Any]] = OrderedDict()


def reset_message_state() -> None:
    """Test-only reset of the process-local message ledger."""
    with _LEDGER_LOCK:
        _LEDGER.clear()


def _now() -> float:
    return time.time()


def _profile_key(value: Any) -> Optional[str]:
    """Stable profile identity from an agent, record, or explicit path."""
    if isinstance(value, dict):
        for key in ("profile_key", "profile_db_path", "db_path"):
            candidate = value.get(key)
            if isinstance(candidate, (str, Path)) and str(candidate):
                return _normalize_path(candidate)
        resume = value.get("resume")
        if isinstance(resume, dict):
            return _profile_key(resume)
        route = value.get("route")
        if isinstance(route, dict):
            return _profile_key(route)
        return None
    if value is None:
        return None
    candidate = getattr(value, "_delegate_profile_key", None)
    if not isinstance(candidate, (str, Path)) or not str(candidate):
        candidate = getattr(getattr(value, "_session_db", None), "db_path", None)
    if isinstance(candidate, (str, Path)) and str(candidate):
        return _normalize_path(candidate)
    return None


def _normalize_path(path: Any) -> str:
    return os.path.normcase(os.path.abspath(os.path.expanduser(str(path))))


def _root_session_id(agent: Any) -> Optional[str]:
    sid = getattr(agent, "_delegate_root_session_id", None)
    if isinstance(sid, str) and sid:
        return sid
    sid = getattr(agent, "session_id", None)
    return str(sid) if isinstance(sid, str) and sid else None


def _root_agent(agent: Any) -> Optional[Any]:
    cur, seen = agent, set()
    for _ in range(16):
        sid = getattr(cur, "session_id", None)
        if isinstance(sid, str) and sid in seen:
            break
        if isinstance(sid, str) and sid:
            seen.add(sid)
        ref = getattr(cur, "_delegate_parent_ref", None)
        parent = ref() if callable(ref) else None
        if parent is None:
            # A delegated child without a live parent chain has no tree root; do
            # not mistake the child itself for the root (its session id is not
            # the root id, even though it carries the root's stamp).
            return None if getattr(cur, "_subagent_id", None) else cur
        cur = parent
    return None


def _lineage_tip(sid: Optional[str], agent: Any) -> Optional[str]:
    if not sid:
        return None
    db = getattr(agent, "_session_db", None)
    resolver = getattr(db, "resolve_resume_session_id", None)
    if callable(resolver):
        try:
            resolved = resolver(sid)
        except (AttributeError, TypeError, ValueError, RuntimeError, OSError):
            resolved = None
        if isinstance(resolved, str) and resolved:
            return resolved
    return sid


def _same_session_id(left: Optional[str], right: Optional[str], agent: Any) -> bool:
    if not left or not right:
        return False
    return left == right or _lineage_tip(left, agent) == _lineage_tip(right, agent)


def sender_identity(agent: Any) -> dict[str, Optional[str]]:
    """Stable model-facing identity for the authoring agent."""
    subagent_id = getattr(agent, "_subagent_id", None)
    session_id = getattr(agent, "session_id", None)
    if isinstance(subagent_id, str) and subagent_id:
        return {"id": subagent_id, "session_id": session_id, "name": subagent_id, "kind": "subagent"}
    if isinstance(session_id, str) and session_id:
        return {"id": "lead", "session_id": session_id, "name": "lead", "kind": "root"}
    return {"id": None, "session_id": None, "name": None, "kind": None}


def _target_public(info: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": info.get("id"),
        "session_id": info.get("session_id"),
        "kind": info.get("kind"),
    }


def _entry_public(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "message_id": entry.get("message_id"),
        "state": entry.get("state"),
        "accepted": entry.get("state") in ("accepted", "delivered"),
        "delivery": entry.get("delivery"),
        "reason": entry.get("reason"),
        "sender": entry.get("sender"),
        "recipient": entry.get("recipient"),
        "error": entry.get("error"),
    }


def message_status(message_id: str) -> dict[str, Any]:
    with _LEDGER_LOCK:
        entry = _LEDGER.get(str(message_id or ""))
        if entry is None:
            return {"message_id": message_id, "state": "unknown", "accepted": False}
        return _entry_public(entry)


def _mark_entry(message_id: str, *, state: str, delivery: Optional[str] = None,
                reason: Optional[str] = None, error: Optional[str] = None) -> None:
    with _LEDGER_LOCK:
        entry = _LEDGER.get(message_id)
        if entry is None:
            return
        if entry.get("state") == "delivered" and state != "delivered":
            return
        entry["state"] = state
        entry["delivery"] = delivery if delivery is not None else entry.get("delivery")
        entry["reason"] = reason
        entry["error"] = error
        entry["updated_at"] = _now()
        done = entry.get("done")
        if state != "pending" and done is not None:
            done.set()


def mark_message_delivered(message_id: str) -> None:
    """Called by the loop/continuation only after the message became a user turn."""
    if message_id:
        _mark_entry(str(message_id), state="delivered", delivery="conversation")


def mark_message_delivered_if_recorded(message_id: str, db: Any, session_ids: Any) -> bool:
    """Promote to ``delivered`` only after the exact message is a stored user row.

    A cold continuation runs ``run_conversation`` in a worker; the user row is
    materialized inside that turn. Stamping at the call boundary would claim
    delivery even when the turn fails before writing anything. This check is the
    honest boundary: no row, no ``delivered``. Database errors are swallowed and
    leave the entry at ``accepted`` (admission already happened).
    """
    mid = str(message_id or "")
    if not mid or db is None:
        return False
    marker = f"[agent message {mid}]"
    if isinstance(session_ids, str):
        session_ids = [session_ids]
    seen = set()
    for sid in session_ids or ():
        if not isinstance(sid, str) or not sid or sid in seen:
            continue
        seen.add(sid)
        try:
            rows = db.get_messages_as_conversation(sid)
        except Exception:
            logger.debug("message delivery transcript lookup failed for %s", sid, exc_info=True)
            continue
        for row in rows or ():
            if (isinstance(row, dict) and row.get("role") == "user"
                    and marker in str(row.get("content") or "")):
                mark_message_delivered(mid)
                return True
    return False


# ── Inbox (busy target) ─────────────────────────────────────────────────────

def _inbox(agent: Any) -> list:
    inbox = getattr(agent, _INBOX_ATTR, None)
    if not isinstance(inbox, list):
        inbox = []
        setattr(agent, _INBOX_ATTR, inbox)
    return inbox


def _inbox_lock(agent: Any) -> Any:
    lock = getattr(agent, _INBOX_LOCK_ATTR, None)
    if lock is None or not hasattr(lock, "__enter__"):
        lock = threading.Lock()
        setattr(agent, _INBOX_LOCK_ATTR, lock)
    return lock


def enqueue_agent_inbox(agent: Any, entry: dict[str, Any]) -> bool:
    """Append one immutable entry. Returns False for a cancelled/closing agent."""
    if getattr(agent, "_interrupt_requested", False):
        return False
    with _inbox_lock(agent):
        _inbox(agent).append(dict(entry))
    return True


def _pop_inbox(agent: Any) -> list[dict[str, Any]]:
    with _inbox_lock(agent):
        entries = list(_inbox(agent))
        _inbox(agent).clear()
    return entries


def _message_row(entries: list[dict[str, Any]]) -> dict[str, Any]:
    blocks = []
    for entry in entries:
        blocks.append(
            f"[agent message {entry['message_id']}]\n"
            f"From agent {entry.get('sender_name') or entry.get('sender_id')} "
            f"({entry.get('sender_id')}):\n{entry.get('content', '')}"
        )
    return {"role": "user", "content": "\n\n".join(blocks), "display_kind": "agent_message"}


def _mark_entries_delivered(entries: list[dict[str, Any]]) -> None:
    for entry in entries:
        mark_message_delivered(str(entry.get("message_id") or ""))


def inject_inbox_messages(agent: Any, messages: list) -> int:
    """Drain the inbox into ONE new user row after the newest tool result.

    Called at the step boundary. If there is no tool result yet, entries stay in
    the inbox for the next boundary or the turn-end hook.
    """
    if not isinstance(messages, list) or not messages:
        return 0
    tool_idx = next((i for i in range(len(messages) - 1, -1, -1)
                     if isinstance(messages[i], dict) and messages[i].get("role") == "tool"), None)
    if tool_idx is None:
        return 0
    entries = _pop_inbox(agent)
    if not entries:
        return 0
    messages.insert(tool_idx + 1, _message_row(entries))
    _mark_entries_delivered(entries)
    return len(entries)


def reopen_finished_turn_for_inbox(agent: Any, messages: list) -> bool:
    """Turn-end hook: an accepted message that lost the final step race gets one
    more iteration in the same conversation. Bounded per turn."""
    if not isinstance(messages, list) or getattr(agent, "_interrupt_requested", False):
        return False
    reopens = getattr(agent, _REOPEN_ATTR, 0)
    if not isinstance(reopens, int) or reopens >= _MAX_REOPENS:
        return False
    entries = _pop_inbox(agent)
    if not entries:
        return False
    messages.append(_message_row(entries))
    setattr(agent, _REOPEN_ATTR, reopens + 1)
    _mark_entries_delivered(entries)
    return True


def reject_undelivered_inbox(agent: Any, reason: str) -> int:
    """Close-time honesty: entries still queued when the run ends were accepted
    but never processed. Mark them rejected rather than leaving a false
    ``accepted`` state behind."""
    entries = _pop_inbox(agent)
    for entry in entries:
        _mark_entry(str(entry.get("message_id") or ""), state="rejected",
                    delivery=None, reason=reason)
    return len(entries)


# ── Target resolution ──────────────────────────────────────────────────────

def _live_records() -> dict[str, dict[str, Any]]:
    from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock
    with _active_subagents_lock:
        return dict(_active_subagents)


def _recent_records() -> dict[str, dict[str, Any]]:
    from tools.delegate_tool_registry import _active_subagents_lock, _recent_subagents
    with _active_subagents_lock:
        return dict(_recent_subagents)


def _resolve_target(sender: Any, target: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    target = str(target or "").strip()
    if not target:
        return None, "invalid_target"
    sender_info = sender_identity(sender)
    root_sid = _root_session_id(sender)
    if target in ("lead", "root"):
        if sender_info["kind"] == "root":
            return None, "self"
        root = _root_agent(sender)
        if root is None:
            return None, "root_unavailable"
        return {
            "id": "lead", "session_id": _root_session_id(root) or root_sid,
            "kind": "root", "agent": root, "record": None, "state": "running"
            if getattr(root, "status", None) == "running" or getattr(root, "_current_turn_id", None) else "inactive",
            "root_session_id": _root_session_id(root) or root_sid, "profile_key": _profile_key(root),
        }, None

    if target in (sender_info.get("id"), sender_info.get("session_id")):
        return None, "self"

    live = _live_records()
    recent = _recent_records()

    record = live.get(target)
    if record is None:
        record = next((r for r in live.values()
                       if str(getattr(r.get("agent"), "session_id", "") or "") == target), None)
    if record is not None:
        agent = record.get("agent")
        sid = record.get("subagent_id") or getattr(agent, "_subagent_id", None) or target
        if sid in (sender_info.get("id"), getattr(sender, "_subagent_id", None)):
            return None, "self"
        return {
            "id": sid, "session_id": getattr(agent, "session_id", None), "kind": "subagent",
            "agent": agent, "record": record, "state": "running",
            "root_session_id": record.get("root_session_id") or _root_session_id(agent),
            "profile_key": record.get("profile_key") or _profile_key(agent),
            "accepting_messages": record.get("accepting_messages", True),
        }, None

    record = recent.get(target)
    if record is None:
        record = next((r for r in recent.values()
                       if str(r.get("session_id") or (r.get("resume") or {}).get("session_id") or "") == target), None)
    if record is not None:
        sid = record.get("subagent_id") or target
        if sid == sender_info.get("id"):
            return None, "self"
        return {
            "id": sid, "session_id": record.get("session_id") or (record.get("resume") or {}).get("session_id"),
            "kind": "subagent", "agent": None, "record": record, "state": record.get("state") or "resumable",
            "root_session_id": record.get("root_session_id") or (record.get("resume") or {}).get("root_session_id"),
            "profile_key": record.get("profile_key") or _profile_key(record),
        }, None

    return None, "unknown_target"


def _authorized(sender: Any, target: dict[str, Any]) -> tuple[bool, Optional[str]]:
    sender_root = _root_session_id(sender)
    target_root = target.get("root_session_id")
    if not sender_root or not target_root:
        return False, "unauthorized"
    if not _same_session_id(sender_root, target_root, sender):
        return False, "unauthorized"
    sender_profile, target_profile = _profile_key(sender), target.get("profile_key")
    if isinstance(target_profile, (str, Path)) and str(target_profile):
        target_profile = _normalize_path(target_profile)
    if not sender_profile or not target_profile or sender_profile != target_profile:
        return False, "unauthorized"
    return True, None


# ── Send engine ────────────────────────────────────────────────────────────

def _fingerprint(sender_id: str, target_id: str, content: str) -> str:
    return hashlib.sha256(f"{sender_id}\0{target_id}\0{content}".encode()).hexdigest()


def _reserve(
    message_id: str, fingerprint: str, sender: dict[str, Any], target: dict[str, Any],
    *, content: str = "", target_input: str = "",
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """``(entry, existing)``; existing is returned for an idempotent duplicate or
    a conflict. The first caller owns the entry."""
    with _LEDGER_LOCK:
        existing = _LEDGER.get(message_id)
        if existing is not None:
            if existing.get("fingerprint") != fingerprint:
                return None, {"conflict": True, "entry": existing}
            return None, {"conflict": False, "entry": existing}
        entry = {
            "message_id": message_id,
            "fingerprint": fingerprint,
            "sender": sender,
            "recipient": _target_public(target),
            "content": content,
            "target_input": target_input,
            "state": "pending",
            "delivery": None,
            "reason": None,
            "error": None,
            "created_at": _now(),
            "updated_at": _now(),
            "done": threading.Event(),
        }
        _LEDGER[message_id] = entry
        while len(_LEDGER) > _LEDGER_CAP:
            _LEDGER.popitem(last=False)
        return entry, None


def _duplicate_for_sender(message_id: str, sender_id: str, target_input: str,
                          content: str) -> Optional[dict[str, Any]]:
    """Replay a duplicate id for its original sender before target resolution.

    A retry must keep working after its target leaves the live/recent registry.
    Only the original sender can replay; a different sender still goes through
    normal target authorization (and then the conflict check), so this does not
    turn the ledger into a cross-tree existence oracle.
    """
    with _LEDGER_LOCK:
        entry = _LEDGER.get(message_id)
        if entry is None or str((entry.get("sender") or {}).get("id") or "") != sender_id:
            return None
        if entry.get("target_input") != target_input or entry.get("content") != content:
            return {"conflict": True, "entry": entry}
        done = entry.get("done")
        pending = entry.get("state") == "pending"
    if pending and done is not None:
        done.wait(5.0)
    return {"conflict": False, "entry": entry}


def _existing_response(message_id: str, existing: dict[str, Any]) -> dict[str, Any]:
    if existing.get("conflict"):
        return {"message_id": message_id, "state": "rejected", "accepted": False,
                "reason": "message_id_conflict",
                "error": "message_id already belongs to a different sender, recipient, or body"}
    prior = existing["entry"]
    done = prior.get("done")
    if done is not None and prior.get("state") == "pending":
        done.wait(5.0)
    return _entry_public(prior)


def _reject(entry: Optional[dict[str, Any]], reason: str, error: Optional[str] = None) -> dict[str, Any]:
    if entry is not None:
        _mark_entry(entry["message_id"], state="rejected", delivery=None, reason=reason, error=error)
        return _entry_public(entry)
    return {"message_id": None, "state": "rejected", "accepted": False, "reason": reason, "error": error}


def _accept(entry: dict[str, Any], delivery: str) -> dict[str, Any]:
    _mark_entry(entry["message_id"], state="accepted", delivery=delivery)
    return _entry_public(entry)


def _owner_agent_for(target: dict[str, Any], sender: Any) -> tuple[Optional[Any], Optional[str]]:
    """The live agent that should own a cold rebuild (preserves the target's parent)."""
    record = target.get("record") or {}
    owner_sid = str(record.get("owner_agent_session_id") or "")
    sender_sid = getattr(sender, "session_id", None)
    if owner_sid and owner_sid == sender_sid:
        return sender, None
    root = _root_agent(sender)
    root_sid = _root_session_id(root) if root is not None else None
    if owner_sid and root_sid and _same_session_id(owner_sid, root_sid, sender):
        return root, None
    for rec in _live_records().values():
        agent = rec.get("agent")
        if agent is not None and str(getattr(agent, "session_id", "") or "") == owner_sid:
            return agent, None
    if not owner_sid:
        return root, None
    return None, "owner_unavailable"


def _send_to_live(entry: dict[str, Any], target: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Queue into the live target's inbox under the registry lock. None = retry."""
    from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock

    agent = target.get("agent")
    target_id = target.get("id")
    with _active_subagents_lock:
        record = _active_subagents.get(target_id)
        if record is None or record.get("agent") is not agent:
            return None
        if record.get("accepting_messages", True) is False or getattr(agent, "_interrupt_requested", False):
            return _reject(entry, "target_cancelled")
        ok = enqueue_agent_inbox(agent, {
            "message_id": entry["message_id"],
            "sender_id": entry["sender"]["id"],
            "sender_name": entry["sender"]["name"],
            "content": entry["content"],
        })
        if not ok:
            return _reject(entry, "target_cancelled")
    return _accept(entry, "next_step_inbox")


def _send_to_root(entry: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    root = target.get("agent")
    if root is None:
        return _reject(entry, "root_unavailable")
    if not (getattr(root, "status", None) == "running" or getattr(root, "_current_turn_id", None)):
        return _reject(entry, "target_idle")
    ok = enqueue_agent_inbox(root, {
        "message_id": entry["message_id"],
        "sender_id": entry["sender"]["id"],
        "sender_name": entry["sender"]["name"],
        "content": entry["content"],
    })
    return _accept(entry, "next_step_inbox") if ok else _reject(entry, "target_cancelled")


def _send_to_stopped(entry: dict[str, Any], target: dict[str, Any], sender: Any) -> dict[str, Any]:
    record = target.get("record") or {}
    state = record.get("state") or "resumable"
    if state != "resumable":
        return _reject(entry, "target_stopping" if state == "stopping" else "target_closed")
    if not record.get("resume") and not record.get("session_id") and not record.get("route_request"):
        return _reject(entry, "not_continuable")
    owner, err = _owner_agent_for(target, sender)
    if owner is None:
        return _reject(entry, err or "owner_unavailable")
    from tools.delegate_tool_continue import continue_subagent

    text = (
        f"[agent message {entry['message_id']}]\n"
        f"From agent {entry['sender']['name']} ({entry['sender']['id']}):\n{entry['content']}"
    )
    try:
        raw = continue_subagent(target.get("id"), text, owner, background=True,
                                message_meta={"message_id": entry["message_id"]})
        result = json.loads(raw) if isinstance(raw, str) else {}
    except Exception as exc:  # health: allow BLE001 -- tool boundary returns an explicit rejected state
        return _reject(entry, "continuation_failed", str(exc))
    if result.get("error"):
        return _reject(entry, "continuation_refused", str(result["error"]))
    return _accept(entry, "continuation")


def send_agent_message(sender_agent: Any, target: Optional[str], message: Optional[str], *,
                       message_id: Optional[str] = None) -> dict[str, Any]:
    """Public engine behind ``agent_message``. Always returns an explicit state."""
    if sender_agent is None:
        return _reject(None, "missing_sender")
    text = str(message or "").strip()
    if not text:
        return _reject(None, "empty_message")
    mid = str(message_id).strip() if message_id is not None else f"msg-{uuid.uuid4().hex}"
    if not _MESSAGE_ID_RE.match(mid):
        return _reject(None, "invalid_message_id")

    sender = sender_identity(sender_agent)
    if not sender.get("id"):
        return _reject(None, "missing_sender")
    target_text = str(target or "").strip()
    duplicate = _duplicate_for_sender(mid, str(sender["id"]), target_text, text)
    if duplicate is not None:
        return _existing_response(mid, duplicate)
    target_info, why = _resolve_target(sender_agent, target_text)
    if target_info is None:
        return _reject(None, why or "invalid_target")
    allowed, why = _authorized(sender_agent, target_info)
    if not allowed:
        return _reject(None, why or "unauthorized")

    fp = _fingerprint(str(sender["id"]), str(target_info["id"]), text)
    entry, existing = _reserve(mid, fp, sender, target_info, content=text, target_input=target_text)
    if existing is not None:
        return _existing_response(mid, existing)

    try:
        if target_info["kind"] == "root":
            return _send_to_root(entry, target_info)

        record = target_info.get("record") or {}
        live = target_info.get("agent") is not None and record.get("agent") is not None
        if live:
            result = _send_to_live(entry, target_info)
            if result is not None:
                return result
            # It finished between resolution and enqueue: re-resolve once and
            # fall through to the cold continuation if it is now retained.
            target_info, why = _resolve_target(sender_agent, str(target or ""))
            if target_info is None or target_info.get("agent") is not None:
                return _reject(entry, why or "target_closed")
        return _send_to_stopped(entry, target_info, sender_agent)
    except Exception as exc:  # health: allow BLE001 -- every failure becomes an explicit message state
        return _reject(entry, "internal_error", str(exc))


# ── Discovery ──────────────────────────────────────────────────────────────

def list_tree_agents(caller_agent: Any) -> list[dict[str, Any]]:
    """Model-facing tree rows for the caller's own root/profile only."""
    if caller_agent is None:
        return []
    root = _root_agent(caller_agent)
    if root is None:
        return []
    root_sid = _root_session_id(root)
    profile = _profile_key(caller_agent)
    caller_info = sender_identity(caller_agent)
    rows: dict[str, dict[str, Any]] = {
        "lead": {
            "id": "lead", "session_id": root_sid, "name": "lead", "kind": "root",
            "status": "running" if getattr(root, "status", None) == "running" else "inactive",
            "parent_id": None, "goal": None, "self": caller_info.get("kind") == "root",
        }
    }

    def same_scope(record: dict[str, Any]) -> bool:
        record_root = record.get("root_session_id")
        if not _same_session_id(root_sid, record_root, caller_agent):
            return False
        record_profile = record.get("profile_key") or _profile_key(record)
        if isinstance(record_profile, (str, Path)) and str(record_profile):
            record_profile = _normalize_path(record_profile)
        return not (profile and record_profile and profile != record_profile)

    for sid, record in _live_records().items():
        if not same_scope(record):
            continue
        agent = record.get("agent")
        rows[sid] = {
            "id": sid, "session_id": getattr(agent, "session_id", None), "name": sid,
            "kind": "subagent", "status": "running" if getattr(agent, "status", None) == "running" else "inactive",
            "parent_id": record.get("parent_id"), "goal": record.get("goal"),
            "self": sid == caller_info.get("id"),
        }
    for sid, record in _recent_records().items():
        if sid in rows or not same_scope(record):
            continue
        state = record.get("state") or "resumable"
        rows[sid] = {
            "id": sid, "session_id": record.get("session_id") or (record.get("resume") or {}).get("session_id"),
            "name": sid, "kind": "subagent",
            "status": "stopping" if state == "stopping" else "inactive",
            "parent_id": record.get("parent_id"), "goal": record.get("goal"),
            "self": sid == caller_info.get("id"),
        }
    return [rows[key] for key in sorted(rows)]
