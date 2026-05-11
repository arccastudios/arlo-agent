"""Runtime configuration — port of vps-runtime/src/config.ts.

Uses a factory function like the TS runtime's loadRuntimeConfig() because
the env var names (ARLO_*, VPS_*) don't follow a single prefix pattern.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class CompressionConfig:
    enabled: bool = True
    message_threshold: int = 40
    keep_first: int = 3
    keep_last: int = 8


@dataclass
class ReflectionConfig:
    enabled: bool = True
    min_tool_calls: int = 3
    min_iterations: int = 2
    min_instruction_length: int = 200


@dataclass
class ScoringConfig:
    """LLM-as-judge task quality scoring. Disable to save Haiku cost."""
    enabled: bool = False   # Off by default — flip on when ready to collect scores


@dataclass
class AgentConfig:
    # provider and model are injected per-task via payload routing config from CP
    max_iterations: int = 25
    hard_timeout_ms: int = 600_000
    max_output_tokens: int = 4096
    tool_result_prune_threshold: int = 6_000
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    reflection: ReflectionConfig = field(default_factory=ReflectionConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)


@dataclass
class RuntimeConfig:
    http_port: int = 8080
    base_url: str = ""
    control_plane_base_url: str = ""
    internal_callback_token: str = ""
    runtime_id: str = "vps-skeleton"
    runtime_name: str = "VPS Skeleton Runtime"
    heartbeat_seconds: int = 30
    max_output_bytes: int = 32_768
    max_task_timeout_seconds: int = 900
    workspace_dir: str = "/tmp/arlo-workspace"
    skill_dirs: list[str] = field(default_factory=list)
    agent: AgentConfig = field(default_factory=AgentConfig)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, "").strip() or default


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is required")
    return value


def _resolve_base_url(http_port: int) -> str:
    explicit = _env("VPS_BASE_URL")
    if explicit:
        return explicit.rstrip("/")
    fly_app = _env("FLY_APP_NAME")
    if fly_app:
        return f"https://{fly_app}.fly.dev"
    return f"http://localhost:{http_port}"


def _resolve_skill_dirs(workspace_dir: str) -> list[str]:
    explicit = _env("VPS_SKILL_DIRS")
    if explicit:
        return [e.strip() for e in explicit.split(",") if e.strip()]
    return [os.path.join(workspace_dir, "skills")]


def load_runtime_config() -> RuntimeConfig:
    """Load config from environment variables — mirrors TS loadRuntimeConfig()."""
    http_port = max(1, int(_env("VPS_HTTP_PORT", "8080")))

    workspace_dir = (
        _env("VPS_WORKSPACE_DIR")
        or _env("VPS_STATE_DIR")
        or "/tmp/arlo-workspace"
    )

    return RuntimeConfig(
        http_port=http_port,
        base_url=_resolve_base_url(http_port),
        control_plane_base_url=_require_env("ARLO_CONTROL_PLANE_BASE_URL").rstrip("/"),
        internal_callback_token=_require_env("ARLO_INTERNAL_CALLBACK_TOKEN"),
        runtime_id=_env("VPS_RUNTIME_ID", "vps-skeleton"),
        runtime_name=_env("VPS_RUNTIME_NAME", "VPS Skeleton Runtime"),
        heartbeat_seconds=max(5, int(_env("VPS_HEARTBEAT_SECONDS", "30"))),
        max_output_bytes=max(1024, int(_env("VPS_MAX_OUTPUT_BYTES", "32768"))),
        max_task_timeout_seconds=max(1, int(_env("VPS_MAX_TASK_TIMEOUT_SECONDS", "900"))),
        workspace_dir=workspace_dir,
        skill_dirs=_resolve_skill_dirs(workspace_dir),
        agent=AgentConfig(
            max_iterations=max(1, int(_env("ARLO_RUNTIME_AGENT_MAX_ITERATIONS", "25"))),
            hard_timeout_ms=max(1000, int(_env("ARLO_RUNTIME_AGENT_HARD_TIMEOUT_MS", "600000"))),
            max_output_tokens=max(1, int(_env("ARLO_RUNTIME_AGENT_MAX_OUTPUT_TOKENS", "4096"))),
            tool_result_prune_threshold=int(_env("ARLO_RUNTIME_AGENT_TOOL_RESULT_PRUNE_THRESHOLD", "6000")),
            compression=CompressionConfig(
                enabled=_env("ARLO_COMPRESSION_ENABLED", "true").lower() == "true",
                message_threshold=max(1, int(_env("ARLO_COMPRESSION_MESSAGE_THRESHOLD", "40"))),
                keep_first=max(0, int(_env("ARLO_COMPRESSION_KEEP_FIRST", "3"))),
                keep_last=max(0, int(_env("ARLO_COMPRESSION_KEEP_LAST", "8"))),
            ),
            reflection=ReflectionConfig(
                enabled=_env("ARLO_REFLECTION_ENABLED", "true").lower() == "true",
                min_tool_calls=max(0, int(_env("ARLO_REFLECTION_MIN_TOOL_CALLS", "3"))),
                min_iterations=max(0, int(_env("ARLO_REFLECTION_MIN_ITERATIONS", "2"))),
                min_instruction_length=max(0, int(_env("ARLO_REFLECTION_MIN_INSTRUCTION_LENGTH", "200"))),
            ),
        ),
    )
