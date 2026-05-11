"""Near-duplicate detection and cleanup for memory DB.

Runs on a threshold trigger (every N saves) to merge near-duplicate
entries. Keeps the newest entry per group, soft-deletes the rest.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone

from .db import get_memory_db

logger = logging.getLogger("arlo_runtime")

_DEDUP_THRESHOLD = 50
_WORD_RE = re.compile(r"[a-zA-Z0-9]+")

# Minimum word overlap ratio to consider two entries near-duplicates
_SIMILARITY_THRESHOLD = 0.7


def increment_save_counter(conn) -> bool:
    """Increment save counter and return True if dedup threshold reached.

    Resets counter when threshold is hit.
    """
    row = conn.execute(
        "SELECT value FROM meta WHERE key = 'saves_since_dedup'"
    ).fetchone()
    current = int(row[0]) if row else 0
    current += 1

    if current >= _DEDUP_THRESHOLD:
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('saves_since_dedup', '0')"
        )
        conn.commit()
        return True

    conn.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('saves_since_dedup', ?)",
        (str(current),),
    )
    conn.commit()
    return False


def _word_set(text: str) -> set[str]:
    """Extract lowercase word set from text."""
    return set(_WORD_RE.findall(text.lower()))


def _similarity(a: set[str], b: set[str]) -> float:
    """Jaccard similarity between two word sets."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def dedup_memories(workspace_dir: str) -> int:
    """Find and soft-delete near-duplicate active memories.

    Algorithm:
    1. Load all active, non-pinned entries (source = agent or extraction)
    2. Compare word sets pairwise
    3. Group entries with high overlap
    4. Keep the newest per group, soft-delete the rest

    Returns count of entries removed.
    """
    conn = get_memory_db(workspace_dir)

    rows = conn.execute(
        "SELECT memory_id, content, created_at FROM memories "
        "WHERE status = 'active' AND pinned = 0 "
        "AND source IN ('agent', 'extraction') "
        "ORDER BY created_at DESC"
    ).fetchall()

    if len(rows) < 2:
        return 0

    # Build word sets
    entries = [
        {"id": r[0], "content": r[1], "created_at": r[2], "words": _word_set(r[1])}
        for r in rows
    ]

    # Track which entries to expire
    to_expire: set[str] = set()
    seen: set[str] = set()

    for i, entry in enumerate(entries):
        if entry["id"] in to_expire or entry["id"] in seen:
            continue
        seen.add(entry["id"])

        # Compare against all later entries (entries are sorted newest-first,
        # so entry[i] is the one we keep)
        for j in range(i + 1, len(entries)):
            other = entries[j]
            if other["id"] in to_expire:
                continue

            sim = _similarity(entry["words"], other["words"])
            if sim >= _SIMILARITY_THRESHOLD:
                to_expire.add(other["id"])

    if not to_expire:
        logger.info("Dedup: scanned %d entries, no duplicates found", len(entries))
        return 0

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    for mid in to_expire:
        # Log what we're removing
        content = next((e["content"] for e in entries if e["id"] == mid), "?")
        logger.info("Dedup: expiring [%s] %s", mid, content[:80])
        conn.execute(
            "UPDATE memories SET status = 'expired', updated_at = ? WHERE memory_id = ?",
            (now, mid),
        )

    conn.commit()
    logger.info("Dedup: soft-deleted %d near-duplicate(s) from %d candidates", len(to_expire), len(entries))
    return len(to_expire)
