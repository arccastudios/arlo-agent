# ADR-003: Python for agent runtime, TypeScript for control plane

**Status:** Accepted  
**Date:** 2025

---

## Context

The two-service architecture (see ADR-001) allows each service to choose its own language and runtime independently. The question was which languages best fit each side.

---

## Decision

- **Agent runtime:** Python 3.11+
- **Control plane:** TypeScript (Node.js)

---

## Reasoning

### Why Python for the agent

**LLM SDK ecosystem.** The Anthropic and OpenAI Python SDKs are the primary, most actively maintained clients. Streaming, tool use, and structured output are first-class in Python. The TypeScript equivalents lag by a release cycle and have historically had more edge cases.

**Shell and subprocess tooling.** The agent's core capability is running shell commands and manipulating files. Python's `asyncio.subprocess`, `shlex`, and file I/O primitives are well-matched to this. Writing a robust async shell harness in Python is significantly less ceremony than in TypeScript.

**Data manipulation.** Memory deduplication (`memory/dedup.py`), BM25 ranking, fact extraction, and prompt assembly all involve text processing and structured data — Python's natural domain.

**SQLite.** Python ships with `sqlite3` in the standard library. No additional dependency, no ORM, no connection pooling complexity.

### Why TypeScript for the control plane

**HTTP/SSE patterns.** The CP is essentially a web server: auth middleware, REST routes, real-time SSE fan-out, WebSocket-adjacent patterns. Node.js has the most mature ecosystem for this (Express/Fastify, and in this project a custom HTTP layer). TypeScript's type system catches wire-contract mistakes at compile time.

**Shared types with web clients.** The web frontend is also TypeScript/React. Sharing type definitions for API responses, turn shapes, and item types across server and client catches integration bugs without a schema generation step.

**Postgres / managed services.** Node.js Postgres clients (pg, Supabase client, Drizzle) are mature and actively maintained. Railway, the CP's host, has native Node.js support and integrates cleanly with Postgres connection poolers.

**BullMQ / Redis.** Scheduled jobs use BullMQ, which is a Node.js library. The Redis integration is native.

### The seam

The two services share no code. The coupling is purely the HTTP wire contract documented in `cp_client.py` and the `README`. Each side can evolve its internal structure independently as long as the contract is preserved.

---

## Alternatives considered

**Python for both.** Would have unified the language and allowed code sharing for type definitions. Rejected because the CP's patterns (SSE, JWT validation, managed Postgres, BullMQ) are better served by the Node.js ecosystem, and the web frontend is already TypeScript.

**TypeScript for both.** Would have allowed sharing the Supabase and Postgres clients. Rejected because the Anthropic TypeScript SDK's streaming and tool-use support has historically been less polished, and Python's subprocess handling is significantly cleaner for the shell-executing agent.

**Go for the agent.** Excellent performance for long-running services. Rejected because the LLM SDK story in Go is immature, and the development speed advantage of Python for iterating on prompts and memory logic outweighs the performance benefit.
