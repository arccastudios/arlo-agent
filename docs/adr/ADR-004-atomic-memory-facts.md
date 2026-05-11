# ADR-004: Atomic facts for agent memory (not consolidated records)

**Status:** Accepted  
**Date:** 2025

---

## Context

The agent accumulates knowledge about the user over time: their role, preferences, project context, feedback on agent behavior. The question was how to structure this knowledge in the memory store.

Two patterns were considered:

1. **Consolidated records** — maintain a single document per topic. "The user's work history" is one evolving blob. When new information arrives, update the document.

2. **Atomic facts** — store each piece of information as a separate, minimal, self-contained string. "Cal works at Oracle" is one fact; "Cal prefers bullet points" is another.

---

## Decision

Store memory as atomic facts, one string per row in the `memories` table.

---

## Reasoning

### Deduplication

Atomic facts deduplicate cleanly. Two facts are near-duplicates if their normalized text has a high word-set Jaccard similarity — a property that is easy to compute on short strings and meaningless on long consolidated records. The dedup pass in `memory/dedup.py` catches "Cal prefers short replies" vs. "User likes concise responses" before both enter the store.

Consolidated records cannot be deduplicated at insert time — you must diff two blobs of prose, which is expensive and lossy.

### Targeted updates

When the user corrects something ("actually I moved to Chicago"), only the affected atomic fact needs to change. The memory tool's `replace` action finds and updates the specific fact. With a consolidated record, the agent would need to read the full document, locate the outdated claim, and rewrite the entire thing — risking hallucinated changes to adjacent content.

### Search composability

Memory search at runtime uses BM25 over the fact strings. Short, specific strings have better term frequency characteristics than long prose — a query for "timezone" matches a fact that says "Cal is in CST" cleanly. In a consolidated "user profile" blob, the signal gets buried in surrounding text.

Atomic facts also compose at retrieval: the agent receives a ranked list of the most relevant facts for the current turn and can reason over them independently.

### Reflection pipeline

The post-task reflection pass (see `agent/reflection.py`) asks the auxiliary model to extract a list of facts from the conversation. The model is instructed to produce one fact per string: short, specific, complete. This maps directly to the storage model. If the storage model were consolidated records, the reflection pass would need to produce diffs against the existing record — a much harder generation task with more failure modes.

### What this costs

**No narrative.** Atomic facts lack the connective tissue of prose. "Cal works at Oracle", "Cal is a senior engineer", "Cal's team owns the billing service" are three separate rows, not a paragraph. For retrieval and reasoning this is fine; for human inspection of the memory store it is slightly harder to read.

**Ordering is implicit.** When multiple facts are injected into the system prompt, they appear as a list with no inherent structure. The prompt (`prompt.py`) labels the section "What you know about the user" and leaves the model to synthesize. In practice this works well — the model handles unordered lists of facts without difficulty.

**Granularity judgment.** The extraction model must decide what counts as an atomic fact vs. a detail not worth storing. The reflection prompt provides explicit guidance on what to save and what to skip. Occasional noise (trivially obvious facts, task-specific details) gets filtered by the dedup pass or the agent's own `memory.remove` tool on subsequent tasks.

---

## Alternatives considered

**Consolidated records per topic.** Easier for a human to read the memory store. Rejected because deduplication, targeted updates, and the reflection pipeline all become significantly harder — the costs compound across every new fact added to the store.

**Vector embeddings for search.** Would improve semantic recall on vague queries. Considered as a future enhancement; the current BM25 + Reciprocal Rank Fusion approach performs well enough for personal-assistant workloads without requiring an embedding model or a vector store. Adding embeddings is additive — it can be layered on without changing the fact storage model.
