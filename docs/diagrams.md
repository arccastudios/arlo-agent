# Architecture diagrams

---

## 1. End-to-end message flow

A user sends a message. The control plane creates a task and dispatches it to the agent. The agent runs its loop, fires progress events back, and completes.

```
User (iOS / web / Discord)
  │
  │  POST /messages  (auth: Supabase JWT)
  ▼
Control Plane
  ├── resolve userId from auth
  ├── getOrCreate(userId) → conversation
  ├── create Turn + USER_MESSAGE item + AgentRun record
  │
  │  POST /execute  (auth: x-arlo-internal-token)
  │  { runId, userId, instruction, routing, ... }
  ▼
arlo-agent (this repo)
  ├── TwoSlotExecutor.submit()  → foreground slot
  ├── JobRunner.run()
  │     ├── load MemorySnapshot (IDENTITY.md, SOUL.md, USER.md, memory facts)
  │     ├── build system prompt
  │     └── AgentLoop.run()
  │           ├─ [iteration 1]
  │           │    LLM call → tool calls → execute tools
  │           │    POST /internal/runs/{id}/tool-calls
  │           │    POST /internal/runs/{id}/progress
  │           ├─ [iteration N ... stop condition]
  │           └─ return final text
  │
  │  POST /internal/runs/{id}/complete
  │  { finalText, summary, usage }
  ▼
Control Plane
  ├── store ASSISTANT_MESSAGE item
  ├── mark Turn COMPLETED
  └── fan out to clients via SSE
  ▼
User sees response
```

---

## 2. Agent loop (one task)

```
JobRunner.run()
  │
  ├── load_memory_snapshot()    ← IDENTITY.md, SOUL.md, USER.md, top-N memories
  ├── build_system_prompt()
  │
  ▼
AgentLoop.run()
  │
  ├──[start]─────────────────────────────────────────────────────────────┐
  │                                                                       │
  │  LLM call (Anthropic / OpenAI-compat)                                 │
  │    ├── streaming: emit interim assistant messages                     │
  │    └── returns: text | tool_calls                                     │
  │                                                                       │
  │  if text only → done, return final text                               │
  │                                                                       │
  │  for each tool_call:                                                  │
  │    ├── sanitize name → canonical tool.id                             │
  │    ├── ToolRegistry.execute(tool_id, args, context)                  │
  │    ├── POST /tool-calls (phase: start)                               │
  │    ├── run tool                                                       │
  │    ├── POST /tool-calls (phase: end, result/error)                   │
  │    └── prune_tool_result() if output > threshold                     │
  │                                                                       │
  │  loop-detection check (LOOP_WINDOW=5, LOOP_THRESHOLD=3)              │
  │    └── if repeated → abort with structured failure                   │
  │                                                                       │
  │  compress_if_needed()                                                 │
  │    └── if messages > threshold → Haiku compresses middle             │
  │                                                                       │
  │  cancellation check (CP poll)                                         │
  │    └── if cancelled → raise CancellationError                        │
  │                                                                       │
  │  iteration += 1  →  continue if < max_iterations (default 25)        │
  │                                                                       │
  └──[loop]──────────────────────────────────────────────────────────────┘
  │
  ▼
JobRunner: capture usage, run reflection, POST /complete
```

---

## 3. Two-slot executor

Tasks are classified on arrival. User-facing tasks (foreground) get a dedicated slot; background tasks queue separately so a slow scheduled job cannot block the user.

```
POST /execute  →  TwoSlotExecutor.submit(data)
                        │
                   classify(origin)
                        │
          ┌─────────────┴──────────────┐
          │                            │
     "user_message"              "webhook" / "scheduled"
     "discord"                   or unknown origin
          │                            │
          ▼                            ▼
   Foreground slot              Background queue (cap: 20)
   (one at a time)              (two concurrent workers)
          │                            │
     busy? → 409                  full? → 503
          │                            │
   asyncio.Task                 asyncio.Queue → worker
          │                            │
          └────────────┬───────────────┘
                       ▼
                 JobRunner.run()
```

---

## 4. Post-task reflection (memory update cycle)

After tasks that exceed a minimum threshold (by default, always for user messages), the agent proposes new memories from the conversation transcript.

```
Task completes
  │
  ▼
should_reflect()?
  ├── always true for user_message origin
  └── threshold check (tool_calls, iterations) for background origins
  │
  ▼
Extraction pass (auxiliary model — Haiku)
  │  Input: full conversation transcript
  │  Prompt: "extract facts worth remembering"
  │  Output: { "facts": ["...", "..."] }
  │
  ▼
For each candidate fact:
  ├── dedup_memories() — Jaccard similarity vs. existing memories
  │     ├── near-duplicate found → skip or replace
  │     └── novel → insert
  └── save to memory/arlo.db with source='reflection'
  │
  ▼
Next task: load_memory_snapshot() picks up new facts
```

---

## 5. Credential request flow

The agent never sees secret values in the LLM context. When a credential is needed, it requests one from the control plane, which presents a secure input UI to the user.

```
Agent (tool call: credentials.request)
  │
  │  POST /internal/credentials/request
  │  { service: "github", label: "GitHub PAT" }
  ▼
Control Plane
  ├── create APPROVAL_REQUEST item in turn
  └── SSE → client shows secure input UI
  │
  ▼ (user types secret in native UI — never in chat)
  │
Control Plane
  ├── encrypt value in Vault (pgsodium)
  └── store in integration_credentials table
  │
Agent polls / receives callback
  │
  ▼
credentials.get("github") → value injected as env var
  (value is never written to LLM context or logs)
```

---

## 6. Webhook wake-up

An external service posts to the agent's registered webhook URL. The control plane verifies the signature and dispatches a task to the agent.

```
External service
  │
  │  POST /webhooks/{handlerId}  (public, no auth)
  ▼
Control Plane
  ├── HMAC-SHA256 signature verify (timingSafeEqual)
  ├── event filter check (eventTypeField + eventFilter)
  ├── truncate payload → 32 KB
  └── substitute payload into handler.instruction template
  │
  │  POST /execute  (internal auth)
  │  { origin: "webhook", instruction: "...", ... }
  ▼
arlo-agent
  └── TwoSlotExecutor → background queue → JobRunner
```
