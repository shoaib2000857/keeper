"""Demonstrate tamper evidence on a real audit log.

Takes the chain produced by demo/run_demo.py, verifies it, then simulates an
insider quietly rewriting one historical decision (an ABORT edited into an
ALLOW) and shows that verification pinpoints the exact entry.

Run after the demo:  python demo/tamper_demo.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from keeper.audit import AuditLog

RUN_DIR = Path(__file__).resolve().parents[1] / "runs" / "demo"


def main() -> None:
    src = RUN_DIR / "audit.jsonl"
    if not src.exists():
        sys.exit("Run demo/run_demo.py first — no audit log found.")

    work = RUN_DIR / "audit_tampered.jsonl"
    shutil.copy(src, work)

    log = AuditLog(work)
    ok, _ = log.verify()
    print(f"[1] Pristine copy: {len(log.entries())} entries — "
          f"{'VERIFIED' if ok else 'BROKEN'}")

    # Find an ABORT decision and falsify it into an ALLOW.
    lines = work.read_text().splitlines()
    target = None
    for i, line in enumerate(lines):
        e = json.loads(line)
        if e["payload"] and e["payload"].get("decision", {}).get("action") == "ABORT":
            target = i
            e["payload"]["decision"]["action"] = "ALLOW"
            e["payload"]["served"] = True
            lines[i] = json.dumps(e, sort_keys=True, separators=(",", ":"))
            break
    work.write_text("\n".join(lines) + "\n")
    print(f"[2] Insider edit: entry seq {target} rewritten ABORT -> ALLOW "
          "(no other bytes touched)")

    ok, bad = AuditLog(work).verify()
    print(f"[3] Re-verification: {'VERIFIED' if ok else 'CHAIN BROKEN'} — "
          f"first inconsistent entry: seq {bad}")
    assert not ok and bad == target
    print("\nThe falsified decision is detected and localised. With the head "
          "hash anchored externally,\nre-writing the rest of the chain to "
          "cover the edit is detectable too.")


if __name__ == "__main__":
    main()
