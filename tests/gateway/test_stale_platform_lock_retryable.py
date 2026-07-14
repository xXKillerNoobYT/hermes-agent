"""Regression test for #54167 — stale platform lock must be retryable.

When a gateway process is killed (SIGKILL, crash) during Telegram
initialization, the scoped lock file survives. On next startup,
``acquire_scoped_lock()`` detects the stale lock and deletes it, but may
still return ``(False, existing_dict)`` to the caller (e.g. if the
unlink fails due to permissions, or a race condition lets another
process grab the lock first).

``_acquire_platform_lock()`` must mark such failures as **retryable**
so the reconnect watcher can retry after a delay — not permanently kill
the platform.

Contract asserted here
----------------------
``_set_fatal_error`` is called with ``retryable=True`` when lock
acquisition fails, regardless of the reason.
"""

import json
import os
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

from gateway.platforms.base import BasePlatformAdapter


class _StubAdapter(BasePlatformAdapter):
    """Minimal concrete subclass for testing _acquire_platform_lock."""

    platform = MagicMock(value="telegram")

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        pass

    async def send(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def get_chat_info(self, chat_id: str) -> Dict[str, Any]:
        return {}


@pytest.fixture()
def adapter():
    """Create a stub adapter with __init__ bypassed."""
    obj = _StubAdapter.__new__(_StubAdapter)
    obj._running = True
    obj._fatal_error_code = None
    obj._fatal_error_message = None
    obj._fatal_error_retryable = True
    obj._fatal_error_handler = None
    obj._platform_lock_scope = None
    obj._platform_lock_identity = None
    obj._status_write_logged = None
    return obj


def test_stale_lock_failure_is_retryable(adapter):
    """Lock failure must be retryable, not permanently fatal (#54167)."""
    with patch(
        "gateway.status.acquire_scoped_lock",
        return_value=(False, {"pid": 99999, "start_time": "2026-01-01T00:00:00Z"}),
    ), patch.object(adapter, "_write_runtime_status_safe"):
        result = adapter._acquire_platform_lock(
            "telegram-bot-token", "test-token", "Telegram bot token"
        )

    assert result is False
    assert adapter._fatal_error_retryable is True
    assert adapter._fatal_error_code == "telegram-bot-token_lock"


def test_null_start_time_lock_with_live_non_gateway_pid_is_stale(monkeypatch, tmp_path):
    """A legacy scoped lock with no start_time must not be kept just because
    macOS can read the reused live PID's start time.

    This mirrors the observed failure: an old Telegram lock recorded
    start_time=None, that PID was later reused by a GitHub Actions runner, and
    the gateway refused to process Telegram messages because it trusted the
    stale lock.
    """
    from gateway import status as status_mod

    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(status_mod, "_pid_exists", lambda pid: pid == 2348)
    monkeypatch.setattr(status_mod, "_get_process_start_time", lambda pid: 178398737612)
    monkeypatch.setattr(status_mod, "_looks_like_gateway_process", lambda pid: False)
    monkeypatch.setattr(status_mod, "_read_process_cmdline", lambda pid: "Runner.Listener run --startuptype service")
    monkeypatch.setattr(
        status_mod,
        "_build_pid_record",
        lambda: {
            "pid": os.getpid(),
            "kind": "hermes-gateway",
            "argv": ["hermes_cli/main.py", "gateway", "run", "--replace"],
            "start_time": 999,
        },
    )

    lock_path = status_mod._get_scope_lock_path("telegram-bot-token", "token-a")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(
        json.dumps(
            {
                "pid": 2348,
                "kind": "hermes-gateway",
                "argv": ["hermes_cli/main.py", "gateway", "run", "--replace"],
                "start_time": None,
                "scope": "telegram-bot-token",
                "identity_hash": "legacy",
                "metadata": {"platform": "telegram"},
            }
        ),
        encoding="utf-8",
    )

    acquired, existing = status_mod.acquire_scoped_lock("telegram-bot-token", "token-a")

    assert acquired is True
    assert existing is None
    new_record = json.loads(lock_path.read_text(encoding="utf-8"))
    assert new_record["pid"] == os.getpid()
    assert new_record["start_time"] == 999
