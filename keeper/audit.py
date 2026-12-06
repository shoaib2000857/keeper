"""Tamper-evident audit log.

Every guarded inference produces one append-only JSONL entry. Entries are
hash-chained: each entry stores the SHA-256 of the previous entry, and its
own hash covers all of its fields including that back-pointer. Editing or
deleting any historical entry breaks every hash after it, so post-hoc
tampering with the decision record is detectable by anyone holding the file.

This gives *tamper evidence*, not tamper *prevention* — an attacker with
write access could rewrite the whole chain from the modified point onward.
Production hardening (out of MVP scope, documented in the README): anchor the
rolling head hash to an external write-once store (WORM bucket, transparency
log, or a regulator endpoint) at fixed intervals.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time

import numpy as np
from pathlib import Path

GENESIS = "0" * 64


def _jsonable(obj):
    """Coerce numpy scalars/arrays into JSON-native types (fail-safe boundary)."""
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _entry_hash(entry: dict) -> str:
    payload = {k: v for k, v in entry.items() if k != "entry_hash"}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class AuditLog:
    """Append-only, hash-chained JSONL log."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._seq, self._head = self._recover()

    def _recover(self) -> tuple[int, str]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return 0, GENESIS
        last = None
        with self.path.open() as f:
            for line in f:
                if line.strip():
                    last = json.loads(line)
        if last is None:
            return 0, GENESIS
        return last["seq"] + 1, last["entry_hash"]

    def append(self, event: str, payload: dict) -> dict:
        with self._lock:
            entry = {
                "seq": self._seq,
                "ts": time.time(),
                "event": event,
                "payload": _jsonable(payload),
                "prev_hash": self._head,
            }
            entry["entry_hash"] = _entry_hash(entry)
            with self.path.open("a") as f:
                f.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")
                f.flush()
            self._seq += 1
            self._head = entry["entry_hash"]
            return entry

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open() as f:
            return [json.loads(line) for line in f if line.strip()]

    def verify(self) -> tuple[bool, int | None]:
        """Walk the chain. Returns (ok, first_bad_seq)."""
        prev = GENESIS
        for i, entry in enumerate(self.entries()):
            if entry.get("seq") != i:
                return False, i
            if entry.get("prev_hash") != prev:
                return False, i
            if _entry_hash(entry) != entry.get("entry_hash"):
                return False, i
            prev = entry["entry_hash"]
        return True, None

    def head(self) -> str:
        """Rolling head hash — the value you would externally anchor."""
        return self._head
