import os
import tempfile

import pytest


@pytest.fixture
def workspace_dir(tmp_path):
    """Create a temporary workspace directory with standard structure."""
    for sub in ("memory", "skills", "integrations", "data", "checkpoints"):
        (tmp_path / sub).mkdir()
    (tmp_path / "memory" / "MEMORY.md").write_text("# Arlo Memory\n")
    (tmp_path / "memory" / "USER.md").write_text("# User Profile\n")
    return str(tmp_path)


@pytest.fixture
def env_vars(workspace_dir):
    """Set minimal env vars for RuntimeConfig."""
    env = {
        "ARLO_CONTROL_PLANE_BASE_URL": "http://localhost:3000",
        "ARLO_INTERNAL_CALLBACK_TOKEN": "test-token",
        "VPS_WORKSPACE_DIR": workspace_dir,
        "ARLO_RUNTIME_AGENT_PROVIDER": "anthropic",
        "ARLO_RUNTIME_AGENT_MODEL": "claude-sonnet-4-6",
        "ANTHROPIC_API_KEY": "test-key",
    }
    with pytest.MonkeyPatch.context() as mp:
        for k, v in env.items():
            mp.setenv(k, v)
        yield env
