"""Tests for the credentials tool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from arlo_runtime.tools.credentials import _credentials_run
from arlo_runtime.tools.registry import HarnessToolError, ToolContext


@dataclass
class _FakeConfig:
    control_plane_base_url: str = "http://localhost:3000"
    internal_callback_token: str = "test-token"


def _make_context(
    credential_map: dict[str, str] | None = None,
    credential_env: dict[str, str] | None = None,
) -> ToolContext:
    return ToolContext(
        config=_FakeConfig(),  # type: ignore[arg-type]
        timeout_ms=5000,
        run_id="run-1",
        conversation_id="conv-1",
        credential_map=credential_map or {},
        credential_env=credential_env or {},
    )


def _mock_response(status_code: int = 200, json_data: Any = None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data or {}
    resp.text = ""
    return resp


@pytest.mark.asyncio
async def test_get_from_credential_map():
    """When credential is pre-loaded, get returns env_var, not value."""
    ctx = _make_context(
        credential_map={"github": "GITHUB_TOKEN"},
        credential_env={"GITHUB_TOKEN": "ghp_abc123"},
    )

    result = await _credentials_run({"action": "get", "service": "github"}, ctx)

    assert result["available"] is True
    assert result["env_var"] == "GITHUB_TOKEN"
    assert "value" not in result
    assert "hint" in result


@pytest.mark.asyncio
async def test_get_fallback_to_cp():
    """When credential not in map, falls back to CP but strips value."""
    ctx = _make_context()
    resp = _mock_response(200, {
        "available": True,
        "service": "github",
        "type": "pat",
        "value": "ghp_abc123",
    })

    with patch("arlo_runtime.tools.credentials.httpx.AsyncClient") as mock_client:
        client_instance = AsyncMock()
        client_instance.get = AsyncMock(return_value=resp)
        mock_client.return_value.__aenter__ = AsyncMock(return_value=client_instance)
        mock_client.return_value.__aexit__ = AsyncMock(return_value=False)

        result = await _credentials_run({"action": "get", "service": "github"}, ctx)

    assert result["available"] is True
    assert result["env_var"] == "GITHUB_TOKEN"
    assert "value" not in result
    assert result["type"] == "pat"


@pytest.mark.asyncio
async def test_get_not_found():
    ctx = _make_context()
    resp = _mock_response(404, {"available": False})

    with patch("arlo_runtime.tools.credentials.httpx.AsyncClient") as mock_client:
        client_instance = AsyncMock()
        client_instance.get = AsyncMock(return_value=resp)
        mock_client.return_value.__aenter__ = AsyncMock(return_value=client_instance)
        mock_client.return_value.__aexit__ = AsyncMock(return_value=False)

        result = await _credentials_run({"action": "get", "service": "github"}, ctx)

    assert result["available"] is False


@pytest.mark.asyncio
async def test_get_requires_service():
    ctx = _make_context()
    with pytest.raises(HarnessToolError, match="service is required"):
        await _credentials_run({"action": "get"}, ctx)


@pytest.mark.asyncio
async def test_set_success():
    ctx = _make_context()
    resp = _mock_response(200, {
        "status": "stored",
        "credentialId": "cred-1",
        "service": "github",
        "type": "pat",
    })

    with patch("arlo_runtime.tools.credentials.httpx.AsyncClient") as mock_client:
        client_instance = AsyncMock()
        client_instance.post = AsyncMock(return_value=resp)
        mock_client.return_value.__aenter__ = AsyncMock(return_value=client_instance)
        mock_client.return_value.__aexit__ = AsyncMock(return_value=False)

        result = await _credentials_run(
            {"action": "set", "service": "github", "value": "ghp_test123"},
            ctx,
        )

    assert result["status"] == "stored"
    assert result["service"] == "github"


@pytest.mark.asyncio
async def test_set_requires_service_and_value():
    ctx = _make_context()
    with pytest.raises(HarnessToolError, match="service is required"):
        await _credentials_run({"action": "set", "value": "token"}, ctx)

    with pytest.raises(HarnessToolError, match="value is required"):
        await _credentials_run({"action": "set", "service": "github"}, ctx)


@pytest.mark.asyncio
async def test_list_returns_metadata():
    ctx = _make_context()
    resp = _mock_response(200, [
        {"credentialId": "c1", "service": "github", "type": "pat"},
        {"credentialId": "c2", "service": "slack", "type": "api_key"},
    ])

    with patch("arlo_runtime.tools.credentials.httpx.AsyncClient") as mock_client:
        client_instance = AsyncMock()
        client_instance.get = AsyncMock(return_value=resp)
        mock_client.return_value.__aenter__ = AsyncMock(return_value=client_instance)
        mock_client.return_value.__aexit__ = AsyncMock(return_value=False)

        result = await _credentials_run({"action": "list"}, ctx)

    assert len(result["credentials"]) == 2
    assert result["credentials"][0]["service"] == "github"


@pytest.mark.asyncio
async def test_request_returns_message_and_populates_input_requests():
    ctx = _make_context()
    result = await _credentials_run(
        {
            "action": "request",
            "service": "notion",
            "reason": "Need to read pages from your workspace",
        },
        ctx,
    )

    assert result["status"] == "requested"
    assert result["service"] == "notion"
    assert "secure input" in result["message"].lower()

    # Verify input_requests was populated on the context
    assert len(ctx.input_requests) == 1
    block = ctx.input_requests[0]
    assert block["type"] == "input"
    assert block["inputType"] == "secret"
    assert block["id"].startswith("input-")
    assert block["label"] == "notion token"
    assert block["service"] == "notion"


@pytest.mark.asyncio
async def test_request_multiple_appends_to_input_requests():
    """Multiple request calls accumulate in input_requests."""
    ctx = _make_context()
    await _credentials_run(
        {"action": "request", "service": "github", "reason": "PR access"},
        ctx,
    )
    await _credentials_run(
        {"action": "request", "service": "slack", "reason": "Send messages"},
        ctx,
    )

    assert len(ctx.input_requests) == 2
    services = {b["service"] for b in ctx.input_requests}
    assert services == {"github", "slack"}
    # IDs should be unique
    ids = [b["id"] for b in ctx.input_requests]
    assert ids[0] != ids[1]


@pytest.mark.asyncio
async def test_request_requires_service_and_reason():
    ctx = _make_context()
    with pytest.raises(HarnessToolError, match="service is required"):
        await _credentials_run({"action": "request", "reason": "need it"}, ctx)

    with pytest.raises(HarnessToolError, match="reason is required"):
        await _credentials_run({"action": "request", "service": "notion"}, ctx)


@pytest.mark.asyncio
async def test_unknown_action():
    ctx = _make_context()
    with pytest.raises(HarnessToolError, match='Unknown action "bogus"'):
        await _credentials_run({"action": "bogus"}, ctx)
