"""Memory system diagnostics — run via SSH for health checks.

Usage:
    fly ssh console --app arlo-agent -C "python3 -m arlo_runtime.memory.diagnostics"
"""

from __future__ import annotations

import os
import sqlite3


def run_diagnostics(db_path: str = "/workspace/memory/arlo.db") -> None:
    if not os.path.exists(db_path):
        print(f"No database at {db_path}")
        return

    conn = sqlite3.connect(db_path)

    # Schema
    sv = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    print(f"Schema version: {sv[0] if sv else '?'}")

    # Counts by status/pinned/source
    print("\n--- Breakdown ---")
    rows = conn.execute(
        "SELECT status, pinned, source, COUNT(*) FROM memories "
        "GROUP BY status, pinned, source ORDER BY status, pinned, source"
    ).fetchall()
    for r in rows:
        pin_label = "pinned" if r[1] else "      "
        print(f"  {r[0]:8} {pin_label} {r[2]:12} {r[3]}")

    # Totals
    total = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    active = conn.execute("SELECT COUNT(*) FROM memories WHERE status='active'").fetchone()[0]
    pinned = conn.execute("SELECT COUNT(*) FROM memories WHERE status='active' AND pinned=1").fetchone()[0]
    expired = conn.execute("SELECT COUNT(*) FROM memories WHERE status='expired'").fetchone()[0]
    print(f"\n--- Totals ---")
    print(f"  Total: {total}  Active: {active}  Pinned: {pinned}  Expired: {expired}")

    # Dedup counter
    sc = conn.execute("SELECT value FROM meta WHERE key='saves_since_dedup'").fetchone()
    print(f"  Saves since last dedup: {sc[0] if sc else 0}/50")

    # FTS health
    fts_count = conn.execute("SELECT COUNT(*) FROM memories_fts").fetchone()[0]
    print(f"  FTS indexed: {fts_count} (should match total: {total})")

    # Recent entries
    print("\n--- Recent Active (newest 10) ---")
    for r in conn.execute(
        "SELECT memory_id, pinned, source, created_at, content "
        "FROM memories WHERE status='active' ORDER BY created_at DESC LIMIT 10"
    ).fetchall():
        pin = "[P]" if r[1] else "   "
        print(f"  {pin} [{r[0]}] ({r[2]:10}) {r[3]} | {r[4][:70]}")

    # Recently expired (dedup victims)
    expired_rows = conn.execute(
        "SELECT memory_id, source, updated_at, content "
        "FROM memories WHERE status='expired' ORDER BY updated_at DESC LIMIT 5"
    ).fetchall()
    if expired_rows:
        print("\n--- Recently Expired (newest 5) ---")
        for r in expired_rows:
            print(f"  [{r[0]}] ({r[1]:10}) expired {r[2]} | {r[3][:70]}")

    conn.close()


if __name__ == "__main__":
    run_diagnostics()
