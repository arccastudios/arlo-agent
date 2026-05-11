"""Prometheus telemetry — privacy-safe agent behavioral metrics.

Tracks HOW the agent works, never WHAT users say. No message content,
no file contents, no tool arguments, no PII. Only structural signals:
counts, durations, categories, and outcomes.

Metrics are exposed via /metrics for Grafana Cloud scraping.
See docs/ops/VPS_AGENT_PIPELINE.md § Observability for full taxonomy.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# ---------------------------------------------------------------------------
# Execution quality
# ---------------------------------------------------------------------------

task_outcome = Counter(
    "arlo_task_outcome",
    "Task outcomes",
    ["status"],  # completed, failed, cancelled, timeout
)

task_duration = Histogram(
    "arlo_task_duration_seconds",
    "Task execution duration",
    ["origin"],  # user_message, webhook, scheduled
    buckets=[1, 5, 10, 30, 60, 120, 300, 600],
)

task_iterations = Histogram(
    "arlo_task_iterations",
    "Loop iterations per task",
    buckets=[1, 2, 3, 5, 8, 13, 20, 30, 50],
)

task_tool_calls = Histogram(
    "arlo_task_tool_calls",
    "Tool calls per task",
    buckets=[0, 1, 2, 5, 10, 20, 50],
)

task_score = Histogram(
    "arlo_task_score",
    "LLM-judge quality score (1-5) per user-initiated task",
    buckets=[1, 2, 3, 4, 5],
)

loop_detected = Counter(
    "arlo_loop_detected",
    "Loop detection triggers",
)

timeout_hit = Counter(
    "arlo_timeout_hit",
    "Timeout occurrences",
    ["type"],  # soft (iterations exhausted), hard (wall clock)
)

# ---------------------------------------------------------------------------
# LLM efficiency
# ---------------------------------------------------------------------------

llm_tokens = Counter(
    "arlo_llm_tokens_total",
    "Token usage",
    ["direction", "model"],  # direction: input, output, cache_read, cache_create
)

llm_requests = Counter(
    "arlo_llm_requests_total",
    "LLM API calls",
    ["model", "provider"],
)

llm_latency = Histogram(
    "arlo_llm_latency_seconds",
    "LLM response time",
    ["model"],
    buckets=[0.5, 1, 2, 5, 10, 30, 60],
)

# ---------------------------------------------------------------------------
# Tool patterns (category only — never arguments or content)
# ---------------------------------------------------------------------------

tool_calls_total = Counter(
    "arlo_tool_calls_total",
    "Tool invocations by category",
    ["tool_category"],
)

tool_errors = Counter(
    "arlo_tool_errors_total",
    "Tool errors by category",
    ["tool_category", "error_type"],
)

tool_duration = Histogram(
    "arlo_tool_duration_seconds",
    "Tool execution time",
    ["tool_category"],
    buckets=[0.1, 0.5, 1, 2, 5, 10, 30, 60],
)

# ---------------------------------------------------------------------------
# Memory system
# ---------------------------------------------------------------------------

memory_action = Counter(
    "arlo_memory_action_total",
    "Memory tool actions",
    ["action"],  # save, search, update, pin, unpin
)

memory_search_results = Histogram(
    "arlo_memory_search_results",
    "Search result count distribution",
    buckets=[0, 1, 2, 3, 5, 10],
)

memory_search_miss = Counter(
    "arlo_memory_search_miss_total",
    "Searches returning zero results",
)

# Signals for when contradiction detection (backlog #32) becomes worth
# building. See docs/planning/improvements/MEMORY_CONTRADICTION_DETECTION.md
# for the trigger criteria these inform.

memory_saves_per_turn = Histogram(
    "arlo_memory_saves_per_turn",
    "memory(save) calls per user_message turn — watches for omnibus / "
    "consolidation behaviour. Healthy shape: mode at 0–2, thin tail. "
    "Spikes to 5+ suggest the atomic-save prompt is being ignored.",
    buckets=[0, 1, 2, 3, 5, 8, 13],
)

memory_content_length = Histogram(
    "arlo_memory_content_length_chars",
    "Character length of content on memory(save) — long tail means "
    "consolidated / omnibus saves. Typical atomic fact is 30–80 chars; "
    "records above 200 are worth inspecting.",
    buckets=[20, 50, 100, 200, 400, 800, 2000],
)

memory_corpus_size = Gauge(
    "arlo_memory_corpus_size",
    "Active memory count (status='active'). Gauge scraped per /metrics "
    "pull. Crossing 200 is one trigger for #32 contradiction detection.",
)

# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------

executor_slot_busy = Gauge(
    "arlo_executor_slot_busy",
    "Slot utilization (1=busy, 0=free)",
    ["slot"],  # foreground, background
)

executor_queue_depth = Gauge(
    "arlo_executor_queue_depth",
    "Background queue depth",
)

executor_rejected = Counter(
    "arlo_executor_rejected",
    "Rejected tasks",
    ["reason"],  # fg_busy, bg_full
)

# ---------------------------------------------------------------------------
# Compression
# ---------------------------------------------------------------------------

compression_triggers = Counter(
    "arlo_compression_triggers",
    "Context compression events",
)


def tool_id_to_category(tool_id: str) -> str:
    """Map tool IDs to privacy-safe categories.

    e.g. 'bash.exec' → 'bash', 'web.search' → 'web',
         'memory.update' → 'memory', 'system.notify' → 'system'
    """
    return tool_id.split(".")[0] if "." in tool_id else tool_id
