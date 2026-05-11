"""Post-task quality scoring — LLM-as-judge for every user-initiated task.

Runs the auxiliary model (Haiku) to evaluate the agent's response for
helpfulness and correctness, informed by the execution trace (reasoning
spans + tool call spans). Fire-and-forget, best-effort.

Part of the quality loop (#4-6): the score flows to usage_events where
it joins with the execution trace (#6) and user feedback (#4) via run_id.

Follows AGENT_METRICS_OBS.md: "compute quality metrics — move beyond
'machine health' to compute 'agent health' via trace-based evals."
"""

from __future__ import annotations

import json
import logging
from typing import Any

import anthropic

from ..telemetry import task_score as tel_task_score
from .extraction import DEFAULT_AUX_MODEL

logger = logging.getLogger("arlo_runtime")

SCORING_PROMPT = """\
You are an evaluator scoring an AI agent's response for quality.

Score 1-5 using this rubric:
  5 — Excellent: fully answers the user's request, correct, well-phrased
  4 — Good: answers correctly with minor issues (verbose, slightly off-topic)
  3 — Acceptable: partially answers or answers with caveats
  2 — Poor: misses key parts of the request or contains errors
  1 — Failed: wrong answer, didn't complete the task, or harmful

Consider:
- Did the agent understand what the user asked?
- Did the agent use the right tools for the job?
- Is the final response accurate and helpful?
- Did the agent's reasoning (shown in the trace) make sense?

Reply with JSON only: {"score": <1-5>, "reason": "<one sentence>"}"""


async def maybe_score_task(
    *,
    instruction: str,
    final_text: str,
    execution_trace: list[dict[str, Any]],
    origin: str,
    api_key: str | None = None,
    model: str = DEFAULT_AUX_MODEL,
    run_id: str,
    cp_base_url: str,
    cp_token: str,
) -> None:
    """Score a completed task. Best-effort, never raises.

    Call via asyncio.create_task() — fire-and-forget alongside reflection.
    """
    try:
        # Only score user-initiated tasks (skip cron, webhooks, background)
        if origin != "user_message":
            logger.info("scoring.skipped reason=not_user_message origin=%s", origin)
            return

        if not api_key:
            logger.warning("scoring.skipped reason=no_api_key")
            return

        # Build the evaluation input
        trace_summary = json.dumps(execution_trace, indent=2)[:1500]
        eval_input = (
            f"User asked: {instruction[:500]}\n\n"
            f"Agent's execution trace ({len(execution_trace)} steps):\n"
            f"{trace_summary}\n\n"
            f"Agent's final response:\n{final_text[:1000]}"
        )

        # Call auxiliary model
        client = anthropic.AsyncAnthropic(api_key=api_key, timeout=15.0)
        response = await client.messages.create(
            model=model,
            max_tokens=128,
            temperature=0.0,
            system=SCORING_PROMPT,
            messages=[{"role": "user", "content": eval_input}],
        )

        logger.info(
            "scoring.usage input_tokens=%d output_tokens=%d model=%s",
            response.usage.input_tokens,
            response.usage.output_tokens,
            model,
        )

        raw = "\n".join(
            block.text for block in response.content if block.type == "text"
        ).strip()

        # Strip markdown code fences if present
        if raw.startswith("```"):
            lines = raw.split("\n")
            lines = [line for line in lines if not line.strip().startswith("```")]
            raw = "\n".join(lines).strip()

        parsed = json.loads(raw)
        score = int(parsed["score"])
        reason = str(parsed.get("reason", ""))

        if not (1 <= score <= 5):
            logger.warning("scoring.invalid_score value=%s", score)
            return

        # Record to Prometheus (Grafana aggregate trends)
        tel_task_score.observe(score)

        # Record to CP via usage_events (Supabase per-event drill-down)
        import httpx

        async with httpx.AsyncClient(timeout=10.0) as http:
            await http.post(
                f"{cp_base_url}/internal/usage-events",
                json={
                    "runId": run_id,
                    "eventType": "task_score",
                    "metadata": {
                        "score": score,
                        "reason": reason,
                        "model": model,
                    },
                },
                headers={
                    "content-type": "application/json",
                    "x-arlo-internal-token": cp_token,
                },
            )

        logger.info("scoring.complete run_id=%s score=%d reason=%s", run_id, score, reason)

    except Exception:
        logger.warning("scoring.failed", exc_info=True)
