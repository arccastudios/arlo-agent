# ADR-001: Two-service architecture (control plane + agent runtime)

**Status:** Accepted  
**Date:** 2025

---

## Context

A personal AI assistant has two fundamentally different runtime profiles that live inside the same product:

1. **Conversation surface** — receives HTTPS requests from mobile and web clients, handles authentication and authorization, persists conversation history, fans out real-time updates via SSE. Requests are short-lived (milliseconds to seconds). The surface must be available, horizontally scalable, and close to managed databases.

2. **Agent loop** — drives a long-running LLM-tool loop that can run for seconds to minutes. Executes shell commands, holds files on disk across tasks, makes outbound LLM API calls. The loop benefits from a single persistent process with a mounted volume and direct filesystem access.

The question was whether to host them in the same process or split them.

---

## Decision

Split into two independent services:

- **Control plane (CP)** — Node.js / TypeScript on Railway. Owns auth, conversation storage (Postgres), scheduling, real-time SSE to clients, and Discord / webhook ingestion.
- **Agent runtime** — Python on a dedicated VM (DigitalOcean) with a persistent volume. Owns the LLM loop, tool execution, workspace files, and local memory (SQLite).

The two services share a narrow, well-defined HTTP contract. The control plane dispatches tasks to the agent via `POST /execute`; the agent calls back to the CP (`/progress`, `/complete`, `/failed`) as it works. No shared database, no shared filesystem.

---

## Consequences

### What this enables

**Each side can optimize independently.** The CP runs on serverless-friendly infrastructure (Railway, Postgres, managed Redis). The agent runs on a bare VM — because shell tools, long-lived processes, and multi-minute tasks simply don't fit a managed function platform.

**Deployment independence.** The CP can be redeployed without touching the agent; the agent can be updated, restarted, or swapped out without interrupting the CP. The CP re-discovers the agent via a heartbeat / registration protocol.

**Runtime profile alignment.** Serverless/edge runtimes impose hard cold-start and wall-clock limits (usually 10–30 seconds). An agent task routinely exceeds those limits. Running the loop in a long-lived process on a VM eliminates the time limit entirely.

**Workspace locality.** The agent's memory (SQLite), skills, identity files, and work-in-progress all live in one directory on one disk. "Back up the agent" means copying that directory. There is no split-brain between in-process state and a remote database.

### What this costs

**Operational surface.** Two services to deploy, monitor, and keep in sync on the wire contract. A wire-contract mismatch (e.g. adding a field on one side without updating the other) causes silent failures at runtime.

**No shared transactions.** The CP and agent cannot atomically update shared state. The design avoids this by making each side the authority for its own domain: CP owns conversation records, agent owns workspace files.

**Latency floor.** Each progress event requires an HTTP round-trip from the agent to the CP. On the same-region deployment (agent in nyc1, CP on Railway US-East), this is roughly 10–30 ms per event — acceptable given task durations of seconds to minutes.

---

## Alternatives considered

**Monorepo, single process.** Would eliminate the HTTP seam and the latency floor. Rejected because the runtime profiles are incompatible: a long-running loop inside a Railway web process would be killed by Railway's request timeout, and deploying shell-executing code to a managed edge platform introduces significant attack surface.

**Shared Postgres for agent memory.** Would unify storage. Rejected — see ADR-002.

**gRPC instead of HTTP callbacks.** More efficient for high-frequency streaming. Rejected — the event rate (one progress event per tool call) is low enough that plain HTTP is sufficient and simpler to debug. If the agent needs to stream token-by-token, SSE on the CP side already handles fan-out.
