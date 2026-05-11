"""Post-task reflection — extract learnings after task completion.

Runs the auxiliary model (configured via CP routing) to identify user preferences,
feedback, project context, and skill candidates from the just-completed conversation.
Saves to memory DB with source='reflection'. Best-effort, fire-and-forget.

Mirrors the extraction.py pattern.
"""

from __future__ import annotations

import logging

from typing import Any

from ..config import ReflectionConfig
from ..workspace.memory import MemorySnapshot, load_memory_snapshot
from .extraction import DEFAULT_AUX_MODEL, _parse_llm_json, save_extracted_facts
from .providers import call_anthropic, call_openai, is_openai_compat
from ..memory.scanning import scan_memory_content

logger = logging.getLogger("arlo_runtime")

REFLECTION_PROMPT = (
    "You just completed a task for a user. Review the conversation and extract "
    "anything worth remembering for future interactions.\n\n"
    "SAVE these (as separate facts):\n"
    "- User preferences (formatting, tone, length, style, workflow preferences)\n"
    "- Explicit feedback or corrections (\"don't do X\", \"I prefer Y\")\n"
    "- Project context (goals, deadlines, people, technical decisions)\n"
    "- Facts about the user (role, interests, timezone, constraints)\n"
    "- Workflows worth reusing (if 5+ tool calls succeeded, summarize the approach)\n\n"
    "DO NOT SAVE:\n"
    "- Task-specific details that won't matter next time\n"
    "- Information already in the provided memory context below\n"
    "- Raw conversation content or tool outputs\n"
    "- Anything speculative — only save what was explicitly stated or clearly demonstrated\n\n"
    "Return ONLY a JSON object with a single key \"facts\" whose value is an array of strings — one fact per entry.\n"
    "Example: {\"facts\": [\"User prefers bullet points\", \"Project uses Railway\"]}\n"
    "Return {\"facts\": []} if nothing new is worth saving."
)

_DEFAULT_REFLECTION_CONFIG = ReflectionConfig()


def should_reflect(
    tool_call_count: int,
    iterations: int,
    instruction: str,
    origin: str,
    reflection_config: ReflectionConfig | None = None,
) -> bool:
    """Decide whether a completed task warrants reflection.

    For user_message turns we ALWAYS reflect — the most valuable memories
    (personal facts, preferences, corrections) show up in short chatty
    turns with zero tool calls. The original size-based threshold skipped
    exactly those turns, which starved the memory system of the content
    that makes it useful.

    Haiku cost per reflection is ~$0.001. The savings from skipping
    trivial turns ("hi") don't justify the loss of never learning from
    "I worked at Microsoft" — a 21-char turn with 0 tool calls.

    For background origins (webhook/scheduled/delegation) we keep the
    size threshold since those are automated and usually don't contain
    new user info worth extracting.
    """
    cfg = reflection_config or _DEFAULT_REFLECTION_CONFIG
    if not cfg.enabled:
        return False
    if origin == "user_message":
        return True
    # Background/automated origins: keep the size threshold to avoid
    # Haiku calls on noise (e.g. a webhook that fires every minute).
    if tool_call_count >= cfg.min_tool_calls:
        return True
    if iterations >= cfg.min_iterations:
        return True
    if len(instruction) > cfg.min_instruction_length:
        return True
    return False


def _build_reflection_input(
    instruction: str,
    conversation: list[dict[str, str]],
    final_text: str,
    memory: MemorySnapshot,
) -> str:
    """Build the input text for the reflection Haiku call."""
    parts: list[str] = []

    # Current memory context (so Haiku knows what's already saved)
    if memory.memory:
        parts.append("=== EXISTING MEMORY (do not duplicate) ===")
        parts.append(memory.memory)
        parts.append("")
    if memory.user:
        parts.append("=== USER PROFILE (do not duplicate) ===")
        parts.append(memory.user)
        parts.append("")

    # The conversation that just happened
    parts.append("=== CONVERSATION ===")
    parts.append(f"[user]: {instruction}")
    for msg in conversation:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        if isinstance(content, str) and content.strip():
            text = content[:1500] + "... [truncated]" if len(content) > 1500 else content
            parts.append(f"[{role}]: {text}")
    parts.append(f"[assistant]: {final_text[:2000]}")

    return "\n\n".join(parts)


async def _call_reflection_model(
    context: str,
    api_key: str,
    model: str = DEFAULT_AUX_MODEL,
    provider: str = "anthropic",
    base_url: str | None = None,
) -> list[str]:
    """Call auxiliary model for reflection. Returns list of facts or []."""
    if is_openai_compat(provider):
        resp = await call_openai(
            api_key, model,
            [
                {"role": "system", "content": REFLECTION_PROMPT},
                {"role": "user", "content": context},
            ],
            [],
            max_output_tokens=1024,
            base_url=base_url,
            response_format={"type": "json_object"},
        )
        logger.info("reflection.usage input_tokens=%d output_tokens=%d model=%s",
                    resp.usage.input_tokens, resp.usage.output_tokens, model)
        raw = (resp.text_content or "").strip()
    else:
        resp = await call_anthropic(
            api_key, model,
            [{"role": "user", "content": context}],
            [],
            REFLECTION_PROMPT,
            max_output_tokens=1024,
        )
        logger.info("reflection.usage input_tokens=%d output_tokens=%d model=%s",
                    resp.usage.input_tokens, resp.usage.output_tokens, model)
        raw = (resp.text_content or "").strip()

    parsed = _parse_llm_json(raw)
    if parsed is None:
        logger.warning("reflection: non-JSON response: %s", raw[:200])
        return []

    # Unwrap {"facts": [...]} if the model returned an object wrapper.
    if isinstance(parsed, dict):
        parsed = next((v for v in parsed.values() if isinstance(v, list)), [])
    if not isinstance(parsed, list):
        return []
    facts = parsed

    # Filter: non-empty strings that pass content scanning
    clean: list[str] = []
    for fact in facts:
        if not isinstance(fact, str) or not fact.strip():
            continue
        violation = scan_memory_content(fact.strip())
        if violation:
            logger.debug("reflection: fact blocked by scanning: %s", violation)
            continue
        clean.append(fact.strip())

    return clean


async def maybe_reflect(
    instruction: str,
    conversation: list[dict[str, str]],
    tool_call_count: int,
    iterations: int,
    final_text: str,
    origin: str,
    workspace_dir: str,
    api_key: str | None = None,
    model: str = DEFAULT_AUX_MODEL,
    provider: str = "anthropic",
    base_url: str | None = None,
    reflection_config: ReflectionConfig | None = None,
    workspace_id: str | None = None,
) -> None:
    """Run post-task reflection. Best-effort, never raises.

    Call this via asyncio.create_task() — fire-and-forget.

    `workspace_id` tags the reflection-saved facts with the active
    workspace. They remain searchable from every workspace (Phase 3 is
    a soft boost, not isolation) but rank higher when the user is back
    in this workspace. Pass None to save reflection facts as global.
    """
    try:
        if not should_reflect(
            tool_call_count, iterations, instruction, origin, reflection_config
        ):
            reason = "background_task" if origin != "user_message" else "below_threshold"
            logger.info(
                "reflection.skipped reason=%s tool_calls=%d iterations=%d",
                reason, tool_call_count, iterations,
            )
            return

        if not api_key:
            logger.warning("reflection.skipped reason=no_api_key")
            return

        # Load current memory so model knows what's already saved
        memory = load_memory_snapshot(workspace_dir)

        # Build input and call auxiliary model
        context = _build_reflection_input(instruction, conversation, final_text, memory)
        facts = await _call_reflection_model(context, api_key, model=model, provider=provider, base_url=base_url)

        if not facts:
            logger.info("reflection.complete facts_saved=0 workspace_id=%s", workspace_id or "-")
            return

        # Save to memory DB (reuse extraction's save function)
        saved = await save_extracted_facts(
            facts,
            workspace_dir,
            source="reflection",
            workspace_id=workspace_id,
        )
        logger.info("reflection.complete facts_saved=%d workspace_id=%s", saved, workspace_id or "-")

    except Exception:
        logger.warning("reflection.failed", exc_info=True)
