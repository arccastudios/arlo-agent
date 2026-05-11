"""Tests for credential_env module — mapping, fetch, system credentials."""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from arlo_runtime.tools.credential_env import (
    SYSTEM_CREDENTIALS,
    SERVICE_ENV_MAP,
    build_bash_env,
    fetch_credential_env,
    service_to_env_var,
)


# ── service_to_env_var ───────────────────────────────────────────────────────


def test_known_services():
    assert service_to_env_var("github") == "GITHUB_TOKEN"
    assert service_to_env_var("openai") == "OPENAI_API_KEY"
    assert service_to_env_var("brave_search") == "BRAVE_SEARCH_API_KEY"
    assert service_to_env_var("slack") == "SLACK_TOKEN"
    assert service_to_env_var("notion") == "NOTION_API_KEY"


def test_unknown_service_fallback():
    assert service_to_env_var("jira") == "JIRA_API_KEY"
    assert service_to_env_var("my-service") == "MY_SERVICE_API_KEY"


def test_all_known_services_mapped():
    for service, env_var in SERVICE_ENV_MAP.items():
        assert service_to_env_var(service) == env_var


# ── build_bash_env ───────────────────────────────────────────────────────────


def test_build_bash_env_merges_credentials():
    cred_env = {"GITHUB_TOKEN": "ghp_abc", "SLACK_TOKEN": "xoxb-123"}
    result = build_bash_env(cred_env)
    assert result["GITHUB_TOKEN"] == "ghp_abc"
    assert result["SLACK_TOKEN"] == "xoxb-123"


def test_build_bash_env_strips_system_credentials():
    # ARLO_INTERNAL_CALLBACK_TOKEN must be stripped (runtime infra key)
    cred_env = {"ARLO_INTERNAL_CALLBACK_TOKEN": "secret", "GITHUB_TOKEN": "ghp_abc"}
    result = build_bash_env(cred_env)
    assert "ARLO_INTERNAL_CALLBACK_TOKEN" not in result
    assert result["GITHUB_TOKEN"] == "ghp_abc"


def test_build_bash_env_allows_user_provider_keys():
    # LLM provider keys from vault are user credentials — NOT stripped
    # (system LLM keys come via payload, not env)
    cred_env = {"ANTHROPIC_API_KEY": "sk-ant-user", "OPENAI_API_KEY": "sk-user"}
    result = build_bash_env(cred_env)
    assert result["ANTHROPIC_API_KEY"] == "sk-ant-user"
    assert result["OPENAI_API_KEY"] == "sk-user"


def test_build_bash_env_strips_all_system_keys():
    for key in SYSTEM_CREDENTIALS:
        result = build_bash_env({key: "should-be-stripped"})
        assert key not in result


def test_build_bash_env_agent_env_overrides():
    cred_env = {"GITHUB_TOKEN": "ghp_from_cred"}
    agent_env = {"GITHUB_TOKEN": "ghp_override"}
    result = build_bash_env(cred_env, agent_env)
    assert result["GITHUB_TOKEN"] == "ghp_override"


def test_build_bash_env_includes_os_environ():
    cred_env = {"GITHUB_TOKEN": "ghp_abc"}
    result = build_bash_env(cred_env)
    # Should contain os.environ keys (like PATH)
    assert "PATH" in result


def test_build_bash_env_empty():
    result = build_bash_env({})
    for key in SYSTEM_CREDENTIALS:
        assert key not in result


# ── fetch_credential_env ─────────────────────────────────────────────────────


class _FakeConfig:
    control_plane_base_url = "http://localhost:3000"
    internal_callback_token = "test-token"


@pytest.mark.asyncio
async def test_fetch_credential_env_success():
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = [
        {"service": "github", "type": "pat", "value": "ghp_test123"},
        {"service": "slack", "type": "api_key", "value": "xoxb-slack"},
    ]

    with patch("arlo_runtime.tools.credential_env.httpx.AsyncClient") as mock_client:
        client_instance = AsyncMock()
        client_instance.get = AsyncMock(return_value=mock_resp)
        mock_client.return_value.__aenter__ = AsyncMock(return_value=client_instance)
        mock_client.return_value.__aexit__ = AsyncMock(return_value=False)

        cred_env, cred_map = await fetch_credential_env(_FakeConfig(), "user-1")  # type: ignore[arg-type]

    assert cred_env["GITHUB_TOKEN"] == "ghp_test123"
    assert cred_env["SLACK_TOKEN"] == "xoxb-slack"
    assert cred_map["github"] == "GITHUB_TOKEN"
    assert cred_map["slack"] == "SLACK_TOKEN"


@pytest.mark.asyncio
async def test_fetch_credential_env_sends_run_id():
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = []

    with patch("arlo_runtime.tools.credential_env.httpx.AsyncClient") as mock_client:
        client_instance = AsyncMock()
        client_instance.get = AsyncMock(return_value=mock_resp)
        mock_client.return_value.__aenter__ = AsyncMock(return_value=client_instance)
        mock_client.return_value.__aexit__ = AsyncMock(return_value=False)

        await fetch_credential_env(_FakeConfig(), "run-42")  # type: ignore[arg-type]

    call_args = client_instance.get.call_args
    assert call_args[1]["headers"]["x-arlo-run-id"] == "run-42"


@pytest.mark.asyncio
async def test_fetch_credential_env_failure_returns_empty():
    with patch("arlo_runtime.tools.credential_env.httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__ = AsyncMock(
            side_effect=Exception("connection refused")
        )
        mock_client.return_value.__aexit__ = AsyncMock(return_value=False)

        cred_env, cred_map = await fetch_credential_env(_FakeConfig(), None)  # type: ignore[arg-type]

    assert cred_env == {}
    assert cred_map == {}


@pytest.mark.asyncio
async def test_fetch_credential_env_non_200_returns_empty():
    mock_resp = MagicMock()
    mock_resp.status_code = 500
    mock_resp.text = "Internal Server Error"

    with patch("arlo_runtime.tools.credential_env.httpx.AsyncClient") as mock_client:
        client_instance = AsyncMock()
        client_instance.get = AsyncMock(return_value=mock_resp)
        mock_client.return_value.__aenter__ = AsyncMock(return_value=client_instance)
        mock_client.return_value.__aexit__ = AsyncMock(return_value=False)

        cred_env, cred_map = await fetch_credential_env(_FakeConfig(), None)  # type: ignore[arg-type]

    assert cred_env == {}
    assert cred_map == {}
