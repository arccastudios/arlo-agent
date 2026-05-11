# arlo-agent

A self-hosted iterative agent runtime in Python. It runs an LLM tool loop with
persistent workspace memory, executes shell + file + web tools, and reports
progress back to a separate **control plane** over HTTP.

This repository is a snapshot of the agent runtime that powers
Arlo — a personal AI assistant. The
runtime is one half of a two-service architecture; the control plane (web/iOS
APIs, conversation storage, auth, scheduling) lives separately and is not
included here. The runtime communicates with the control plane through a small,
well-defined HTTP contract documented below.

It is shared standalone for **architectural review**.

---

## Why two services

A personal agent has two very different runtime profiles:

1. **Conversation surface** — short-lived HTTPS requests, web/mobile clients,
   auth, persistence. Wants horizontal scale, managed Postgres, edge latency.
2. **Agent loop** — long-running (seconds to minutes), holds a workspace on
   disk, runs untrusted shell commands, makes outbound LLM calls. Wants a
   persistent VM with a mounted volume and a single tenant per process.

Co-locating them creates the wrong tradeoffs in both directions: serverless
edge functions can't hold a multi-minute agent loop, and a long-lived VM is a
poor fit for a chat HTTP API. Splitting them lets each side optimise
independently.

```
                 ┌────────────────┐
   user clients →│ Control Plane  │  HTTP/SSE
   (iOS / web)   │  (separate)    │
                 └───────┬────────┘
                         │  POST /execute            ← dispatches a task
                         │  POST /cancel/{run_id}    ← cancels in-flight
                         ▼
                 ┌────────────────┐
                 │  arlo-agent    │  ← this repo
                 │  (FastAPI +    │
                 │   tool loop)   │
                 └───────┬────────┘
                         │  POST /internal/runs/{id}/progress
                         │  POST /internal/runs/{id}/tool-calls
                         │  POST /internal/runs/{id}/messages
                         │  POST /internal/runs/{id}/complete | /failed
                         │  POST /internal/runtime/register | /heartbeat
                         ▼
                 ┌────────────────┐
                 │ Control Plane  │  persists, fans out to clients via SSE
                 └────────────────┘
```

The agent **pulls instructions in**, **pushes events out**. The control plane
never reaches into the agent's filesystem; the agent never queries the control
plane's database. The only coupling is the wire contract.

---

## Architecture at a glance

### Process model

A single Python process per VM. Inside it:

- **FastAPI HTTP server** (`server.py`) — receives `/execute` and `/cancel`
  from the control plane (shared-secret header auth), exposes `/health` and
  `/metrics` (Prometheus).
- **Two-slot executor** (`executor.py`) — exactly one foreground task at a
  time (user-facing, returns 409 if busy) plus a bounded background queue
  (webhooks, cron, delegated work). Origin field on the payload decides which
  slot; unknown origins default to background to protect the foreground slot.
- **Heartbeat loop** — periodic `register` + `heartbeat` to the control plane;
  re-registers on 404 so a control-plane restart recovers the runtime without
  manual intervention.
- **Job runner** (`job_runner.py`) — orchestrates one task: build prompt,
  drive the agent loop, summarise, emit completion.
- **Agent loop** (`agent/loop.py`) — iterative LLM-tool loop. Loop detection,
  context compression (Haiku), output budget enforcement, cancellation polling.

### Persistent workspace

Every agent has a workspace directory on disk. It survives across tasks and
process restarts; that's where the agent's identity and memory live.

```
${WORKSPACE_DIR}/
  IDENTITY.md         ← who the agent is (name, vibe)
  SOUL.md             ← behavioural principles
  BOOTSTRAP.md        ← first-run script (deletes itself when done)
  memory/
    arlo.db           ← SQLite: pinned + searchable memories, conversation turns
    USER.md           ← what the agent has learned about the user
  skills/             ← reusable procedures the agent has authored
    <skill-name>/SKILL.md
  integrations/       ← scripts / tools the agent has built for itself
  data/               ← user files, downloads, working projects
```

The control plane stores conversations and identity tables (multi-user,
multi-device); the agent's workspace is the **agent's** brain. They're
deliberately separate sources of truth.

### Tool harness

Tools are registered in `tools/registry.py`. Each is a small async callable
that takes structured args and a context object (workspace dir, run id,
control-plane callbacks for things like credential requests).

| Tool         | Purpose |
|---|---|
| `bash.exec`         | Shell with timeout, output cap, sandbox constraints |
| `bash.process`      | Background process tracking |
| `file.read/write/edit` | File operations within workspace |
| `web.search/fetch`  | Brave Search + HTML→markdown fetch |
| `memory`            | Atomic facts: save/search/update/pin |
| `skill.manage`      | Create/view/update reusable procedures |
| `todo`              | Per-task checklist |
| `system.notify`     | Surface a message to the user (background tasks) |
| `system.schedule`   | Create/update/cancel cron + one-shot jobs |
| `system.webhook`    | Register HTTP endpoints that wake the agent |
| `credentials`       | Request a secret via secure UI; never see the value in chat |

Adding a tool is ~50 lines: define an async run function, register it, and
the agent loop picks it up next iteration.

### Memory model

Memory is local SQLite (`memory/arlo.db`) — not in the cloud. Two reasons:

- **Latency.** A memory search runs every iteration of the loop. Round-tripping
  to a managed Postgres for that would dominate task latency.
- **Locality of reference.** The agent's memory is meaningful only in the
  context of its workspace files (skills, USER.md). Keeping them on the same
  disk makes "back up the agent" mean copying one directory.

Memories are **atomic facts** ("Cal works at Oracle") rather than consolidated
records ("Cal's work history…"). Atomic facts deduplicate, update, and compose
correctly at retrieval; consolidated records fight all three. The
prompt enforces this discipline (`prompt.py`).

A `dedup_memories` pass runs on insert to catch near-duplicates with a
word-set Jaccard similarity check (`memory/dedup.py`).

### Iteration discipline

Three things keep the loop tractable:

1. **Loop detection** — if the same tool call repeats N times in a row, abort
   with a structured failure. Cheaper than burning 25 iterations on a bug.
2. **Context compression** — once the message list grows past a threshold,
   compress the middle via Haiku, keep the first N and last N messages
   verbatim. Bounds prompt growth without losing recent context.
3. **Tool-result pruning** — tool outputs over a threshold get truncated in
   the prompt while the full result remains in the event stream for the
   control plane to render.

### Reflection (post-task)

After every task with enough work in it (configurable thresholds), a
reflection pass runs an extraction model over the transcript and proposes
new memories. The agent doesn't write them blind — extraction returns
candidates that get deduped against existing memory before insertion.

---

## The control-plane seam

The runtime talks to the control plane through one class:
[`cp_client.py`](src/arlo_runtime/cp_client.py). It's a thin async HTTP client
with retry on transient (5xx, network) and immediate raise on permanent (4xx)
failures.

```python
class ControlPlaneClient:
    async def register_runtime(self, *, runtime_id, name, base_url, eligible_skills): ...
    async def heartbeat(self, runtime_id): ...
    async def progress(self, run_id, *, runtime_id, status, step_id, message, metadata): ...
    async def tool_call(self, run_id, *, step_id, tool_id, phase, args, result, error, metadata): ...
    async def interim_message(self, run_id, *, text, iteration, metadata): ...
    async def complete(self, run_id, *, runtime_id, summary, outputs): ...
    async def failed(self, run_id, *, runtime_id, error, failed_step_id, retryable, details): ...
```

To run the agent against a different control plane (or no control plane at
all), implement the same surface. Authentication is a shared secret in the
`x-arlo-internal-token` header — both directions.

The wire payload accepted on `POST /execute` is normalised in
[`types.py:normalize_job_payload`](src/arlo_runtime/types.py) so the runtime
can accept both the rich production payload and a simpler shape for testing.

---

## What's deliberately not here

- **Control plane source.** Different repo, different runtime profile (Node/TS).
  See `cp_client.py` for the contract.
- **Deployment infra.** No Fly/Railway/Docker Compose or cloud-init — those
  are orchestration choices, not part of the runtime's design. A neutral
  `Dockerfile` is included as a starting point.
- **Auth/identity for end users.** The runtime trusts the control plane's
  authenticated dispatch; user-facing auth lives there.
- **Observability backends.** `/metrics` is plain Prometheus; pick your own
  scrape target.

---

## Running locally

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .[dev]

cp .env.example .env
# fill in ANTHROPIC_API_KEY, ARLO_CONTROL_PLANE_BASE_URL, ARLO_INTERNAL_CALLBACK_TOKEN
# point ARLO_CONTROL_PLANE_BASE_URL at your CP (or any HTTP server that
# returns 2xx on the /internal/runtime/* endpoints to start).

PYTHONPATH=src python -m arlo_runtime
```

The runtime registers, then listens on `:8080`. Dispatch a task:

```bash
curl -X POST http://localhost:8080/execute \
  -H "x-arlo-internal-token: $ARLO_INTERNAL_CALLBACK_TOKEN" \
  -H "content-type: application/json" \
  -d '{
    "runId": "demo-1",
    "origin": "user_message",
    "instruction": "Read README.md and summarise it in three sentences.",
    "routing": {"primary": {"provider": "anthropic", "model": "claude-sonnet-4-6"}}
  }'
```

Progress events get POSTed to your control plane. `/health` returns slot status.

### Tests

```bash
PYTHONPATH=src python -m pytest tests/ -q
```

Some integration tests skip if `python-multipart` or network access isn't
available. Unit coverage stays green offline.

---

## Repository layout

```
src/arlo_runtime/
  server.py           ← FastAPI: /execute, /cancel, /health, /metrics
  main.py             ← boot: workspace → register → heartbeat → serve
  executor.py         ← two-slot foreground/background routing
  job_runner.py       ← orchestrates one task end-to-end
  cp_client.py        ← control-plane HTTP client (the seam)
  config.py           ← env-driven config
  prompt.py           ← system prompt assembly (identity, memory, skills, context)
  types.py            ← wire-contract types + payload normalisation
  telemetry.py        ← Prometheus counters/histograms
  file_routes.py      ← read/list workspace files for the CP file browser

  agent/              ← the LLM loop
    loop.py             — iterative tool loop, loop detection, budget, cancellation
    providers.py        — Anthropic + OpenAI adapters
    compression.py      — Haiku context compression
    extraction.py       — post-task fact extraction (reflection input)
    reflection.py       — propose new memories from a transcript
    scoring.py          — LLM-as-judge task scoring (off by default)
    budget.py           — output token budgeting
    redact.py           — PII/secret redaction in transcripts

  tools/              ← the tool harness
  memory/             ← SQLite memory store + dedup + diagnostics
  workspace/          ← bootstrap, checkpointing, identity/USER.md loaders
  execution/          ← shell sandbox: constraints, policy, redaction

templates/            ← the seed files copied into a fresh workspace
tests/                ← pytest, ~25 modules
docs/
  diagrams.md         ← sequence + flow diagrams for all major paths
  adr/                ← architecture decision records
    ADR-001-two-service-split.md
    ADR-002-sqlite-agent-memory.md
    ADR-003-language-split.md
    ADR-004-atomic-memory-facts.md
```

---

## Architecture decisions

The [`docs/adr/`](docs/adr/) directory contains short decision records for the non-obvious choices:

- [ADR-001](docs/adr/ADR-001-two-service-split.md) — why the agent and control plane are separate services
- [ADR-002](docs/adr/ADR-002-sqlite-agent-memory.md) — why agent memory is local SQLite rather than cloud Postgres
- [ADR-003](docs/adr/ADR-003-language-split.md) — why Python for the agent, TypeScript for the control plane
- [ADR-004](docs/adr/ADR-004-atomic-memory-facts.md) — why memory stores atomic facts rather than consolidated records

Sequence and flow diagrams (message flow, agent loop, two-slot executor, reflection cycle, credential request, webhook wake-up) are in [`docs/diagrams.md`](docs/diagrams.md).

---

## License

MIT. See [LICENSE](LICENSE).
