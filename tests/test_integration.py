"""Integration test — verify the server accepts and dispatches tasks."""

import pytest
from fastapi.testclient import TestClient

from arlo_runtime.executor import TwoSlotExecutor
from arlo_runtime.server import create_app


@pytest.fixture
def integration_app():
    """Create a test app that tracks executions."""
    executions = []
    executor = TwoSlotExecutor()

    async def on_execute(data):
        executions.append(data)

    app = create_app(
        internal_token="int-test-token",
        executor=executor,
        on_execute=on_execute,
    )
    return app, executions


def test_full_flow(integration_app):
    app, executions = integration_app
    client = TestClient(app)

    # 1. Health check
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    # 2. Submit task
    resp = client.post(
        "/execute",
        json={
            "runId": "integration-test-1",
            "conversationId": "conv-1",
            "requestedAt": "2024-01-01T00:00:00Z",
            "context": {
                "recentMessages": [
                    {
                        "messageId": "m1",
                        "role": "user",
                        "orderIndex": 0,
                        "timestamp": "2024-01-01T00:00:00Z",
                        "text": "Hello Arlo",
                    }
                ],
                "recentItems": [],
            },
        },
        headers={"x-arlo-internal-token": "int-test-token"},
    )
    assert resp.status_code == 202
    assert resp.json()["accepted"] is True


def test_404_for_unknown_routes(integration_app):
    app, _ = integration_app
    client = TestClient(app)
    resp = client.get("/unknown")
    assert resp.status_code == 404
