# ADR-002: SQLite for agent memory (not cloud Postgres)

**Status:** Accepted  
**Date:** 2025

---

## Context

The agent maintains a persistent memory store: atomic facts the agent has learned about the user, pinned reference material, and a history of conversation turns used for search. Every iteration of the agent loop runs a memory search to inject relevant context into the system prompt. The question was where to store this data.

Options evaluated:

1. SQLite file on the agent VM volume
2. The control plane's managed Postgres instance
3. A dedicated vector database (Pinecone, pgvector)

---

## Decision

Store agent memory in SQLite on the same volume as the rest of the workspace (`memory/arlo.db`).

---

## Consequences

### Latency

Memory search runs every loop iteration — multiple times per task. A local SQLite query completes in under 1 ms. A round-trip to a managed Postgres instance in a different region adds 20–50 ms per query. At 5–15 iterations per task, that latency compounds into noticeable task slowdown.

### Locality of reference

The agent's memory only makes sense in the context of its other workspace artifacts: `IDENTITY.md`, `USER.md`, skill files, and work-in-progress in `data/`. Keeping memory on the same disk makes the workspace self-contained. "Migrate the agent to a new VM" means copying one directory; "back up the agent's brain" means the same.

### Operational simplicity

No additional service to provision. No credentials to rotate. No migration tool to run when the schema changes — SQLite migrations are applied at startup via simple `CREATE TABLE IF NOT EXISTS` statements.

### What this costs

**No multi-agent shared memory.** If a second agent process were introduced for the same user, they could not share the SQLite file without locking contention. This is acceptable: the current design is explicitly single-tenant (one agent process per user). Any future multi-agent design would need a shared store, but that is a different architecture than what this codebase implements.

**Not managed.** SQLite on a VM volume is backed up only if the VM snapshot policy includes it. This is mitigated by: (a) memories being reconstructable from conversation history in the CP's Postgres, and (b) the volume being snapshotted on the host.

**No horizontal scale.** A single SQLite file cannot be read/written by multiple processes simultaneously without WAL mode and careful locking. Again, this is a deliberate fit for a single-tenant personal agent.

---

## Alternatives considered

**Managed Postgres via control plane.** Would allow the CP to inspect memory for debugging. Rejected on latency grounds — per-iteration round-trips dominate task time, and the memory system exists precisely to make the loop fast.

**pgvector.** Good for pure semantic search. Rejected because the memory search combines BM25 keyword ranking, pinned-fact boosting, and recency tiebreaking — logic that is easier to implement and evolve in Python than as Postgres stored functions. SQLite with a custom Python ranking layer gives full control over the scoring formula without a managed extension dependency.

**In-process Python dict (in-memory).** Zero latency, but survives neither process restarts nor task boundaries. Rejected — persistence across tasks is the whole point.
