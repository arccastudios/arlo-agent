"""credentials tool — manage API keys and secrets for external services."""

from __future__ import annotations

import uuid
from typing import Any

import httpx

from .credential_env import service_to_env_var
from .registry import HarnessTool, HarnessToolError, ToolContext


async def _credentials_run(
    input: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    action = input.get("action", "")
    cp_base_url = context.config.control_plane_base_url
    token = context.config.internal_callback_token

    headers: dict[str, str] = {
        "content-type": "application/json",
        "x-arlo-internal-token": token,
    }
    if context.run_id:
        headers["x-arlo-run-id"] = context.run_id

    async with httpx.AsyncClient(timeout=10.0) as client:
        if action == "get":
            service = input.get("service", "")
            if not service or not service.strip():
                raise HarnessToolError(
                    "INVALID_INPUT", "service is required for get action."
                )
            service = service.strip()

            # Check if credential was pre-loaded into credential_env
            if service in context.credential_map:
                cred_info = context.credential_map[service]
                env_var = cred_info["env_var"]
                is_platform = cred_info.get("is_platform", False)
                return {
                    "available": True,
                    "service": service,
                    "env_var": env_var,
                    "credentialScope": "platform" if is_platform else "user",
                    "hint": f"Use ${env_var} in bash commands. The value is injected into the environment automatically.",
                }

            # Fallback: query CP, but never return the raw value
            resp = await client.get(
                f"{cp_base_url}/internal/credentials/{service}",
                headers=headers,
            )
            if resp.status_code == 404:
                return {"available": False, "service": service}
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "CREDENTIAL_ERROR",
                    f"Failed to get credential: {resp.status_code} {resp.text}",
                )
            data = resp.json()
            env_var = service_to_env_var(service)
            return {
                "available": data.get("available", True),
                "service": service,
                "type": data.get("type"),
                "env_var": env_var,
                "credentialScope": "user",
                "hint": f"Use ${env_var} in bash commands. The value is injected into the environment automatically.",
            }

        elif action == "set":
            service = input.get("service", "")
            value = input.get("value", "")
            if not service or not service.strip():
                raise HarnessToolError(
                    "INVALID_INPUT", "service is required for set action."
                )
            if not value or not value.strip():
                raise HarnessToolError(
                    "INVALID_INPUT", "value is required for set action."
                )

            payload: dict[str, Any] = {
                "service": service.strip(),
                "value": value.strip(),
            }
            description = input.get("description")
            if description:
                payload["description"] = description

            resp = await client.post(
                f"{cp_base_url}/internal/credentials",
                json=payload,
                headers=headers,
            )
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "CREDENTIAL_ERROR",
                    f"Failed to store credential: {resp.status_code} {resp.text}",
                )
            return resp.json()

        elif action == "list":
            resp = await client.get(
                f"{cp_base_url}/internal/credentials",
                headers=headers,
            )
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "CREDENTIAL_ERROR",
                    f"Failed to list credentials: {resp.status_code}",
                )
            return {"credentials": resp.json()}

        elif action == "search":
            query = input.get("query", "")
            if not query or not query.strip():
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "query is required for search action.",
                )
            resp = await client.get(
                f"{cp_base_url}/internal/credentials",
                params={"q": query.strip()},
                headers=headers,
            )
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "CREDENTIAL_ERROR",
                    f"Failed to search credentials: {resp.status_code}",
                )
            return {"credentials": resp.json()}

        elif action == "update":
            service = input.get("service", "")
            if not service or not service.strip():
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "service is required for update action.",
                )
            update_payload: dict[str, Any] = {}
            new_service = input.get("new_service")
            if new_service:
                update_payload["service"] = new_service
            new_type = input.get("new_type")
            if new_type:
                update_payload["type"] = new_type
            description = input.get("description")
            if description is not None:
                update_payload["description"] = description

            if not update_payload:
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "At least one of new_service, new_type, or description is required for update.",
                )

            resp = await client.patch(
                f"{cp_base_url}/internal/credentials/{service.strip()}",
                json=update_payload,
                headers=headers,
            )
            if resp.status_code == 404:
                return {"error": "Credential not found", "service": service.strip()}
            if resp.status_code >= 400:
                raise HarnessToolError(
                    "CREDENTIAL_ERROR",
                    f"Failed to update credential: {resp.status_code} {resp.text}",
                )
            return resp.json()

        elif action == "request":
            service = input.get("service", "")
            reason = input.get("reason", "")
            if not service or not service.strip():
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "service is required for request action.",
                )
            if not reason or not reason.strip():
                raise HarnessToolError(
                    "INVALID_INPUT",
                    "reason is required for request action.",
                )

            context.input_requests.append({
                "type": "input",
                "inputType": "secret",
                "id": f"input-{uuid.uuid4().hex[:8]}",
                "label": f"{service.strip()} token",
                "service": service.strip(),
            })

            return {
                "status": "requested",
                "service": service.strip(),
                "message": "A secure input field will be shown to the user.",
            }

        else:
            raise HarnessToolError(
                "INVALID_INPUT", f'Unknown action "{action}".'
            )


credentials_tool = HarnessTool(
    id="credentials",
    description=(
        "Manage credentials and API keys for external services.\n\n"
        "Actions:\n"
        "- get: Check if a credential is available. Returns {available: true, "
        "env_var: 'GITHUB_TOKEN'} — use $ENV_VAR in bash commands. "
        "Values are injected into the subprocess environment automatically; "
        "you never see the raw secret.\n"
        "- set: Store a credential the agent acquired (e.g., webhook secret, "
        "generated token).\n"
        "- list: Show what credentials are configured (metadata only, no values).\n"
        "- search: Search credentials by service name or description. "
        "Returns matching metadata.\n"
        "- update: Update credential metadata (service name, type, description) "
        "without changing the value.\n"
        "- request: Ask the user to provide a credential with context about "
        "why it's needed.\n\n"
        "IMPORTANT: Credentials are injected as environment variables. After "
        "'get' confirms availability, use the env_var name (e.g. $GITHUB_TOKEN) "
        "in bash commands. Never ask for or expect raw credential values.\n\n"
        "Common services: github, notion, linear, slack, brave_search, openai, "
        "anthropic"
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["get", "set", "list", "search", "update", "request"],
                "description": (
                    "get = retrieve credential. set = store credential. "
                    "list = show all configured. search = find by query. "
                    "update = modify metadata. request = ask user."
                ),
            },
            "service": {
                "type": "string",
                "description": (
                    "Service name (e.g., 'github', 'notion', 'slack'). "
                    "Required for get, set, update, and request."
                ),
            },
            "value": {
                "type": "string",
                "description": (
                    "The credential value (API key, token, etc.). "
                    "Required for set."
                ),
            },
            "description": {
                "type": "string",
                "description": (
                    "Optional description of what this credential is for. "
                    "Used in set and update."
                ),
            },
            "reason": {
                "type": "string",
                "description": (
                    "Why the credential is needed. Required for request."
                ),
            },
            "query": {
                "type": "string",
                "description": (
                    "Search query string. Required for search action."
                ),
            },
            "new_service": {
                "type": "string",
                "description": (
                    "New service name to rename the credential to. "
                    "Used in update."
                ),
            },
            "new_type": {
                "type": "string",
                "enum": ["api_key", "pat", "oauth_access", "oauth_refresh", "secret"],
                "description": (
                    "New credential type. Used in update."
                ),
            },
        },
        "required": ["action"],
    },
    run=_credentials_run,
)
