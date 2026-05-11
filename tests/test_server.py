"""Tests for the HTTP server."""

import pytest
from fastapi.testclient import TestClient

from arlo_runtime.executor import TwoSlotExecutor
from arlo_runtime.server import create_app


@pytest.fixture
def app():
    executed = []
    executor = TwoSlotExecutor()

    async def on_execute(data):
        executed.append(data)

    return create_app(
        internal_token="test-token",
        executor=executor,
        on_execute=on_execute,
    ), executed, executor


@pytest.fixture
def client(app):
    return TestClient(app[0])


@pytest.fixture
def executed(app):
    return app[1]


def test_health_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "slots" in data
    assert data["slots"]["foreground"]["busy"] is False
    assert data["slots"]["background"]["busy"] is False


def test_execute_requires_auth(client):
    resp = client.post("/execute", json={"runId": "r1"})
    assert resp.status_code == 401


def test_execute_rejects_wrong_token(client):
    resp = client.post(
        "/execute",
        json={"runId": "r1"},
        headers={"x-arlo-internal-token": "wrong"},
    )
    assert resp.status_code == 401


def test_execute_requires_run_id(client):
    resp = client.post(
        "/execute",
        json={},
        headers={"x-arlo-internal-token": "test-token"},
    )
    assert resp.status_code == 400


def test_execute_returns_202(client):
    resp = client.post(
        "/execute",
        json={"runId": "run-123", "origin": "user_message", "requestedAt": "2024-01-01T00:00:00Z"},
        headers={"x-arlo-internal-token": "test-token"},
    )
    assert resp.status_code == 202
    data = resp.json()
    assert data["accepted"] is True
    assert data["runId"] == "run-123"


def test_cancel_requires_auth(client):
    resp = client.post("/cancel/run-123")
    assert resp.status_code == 401


def test_cancel_returns_404_for_unknown_run(client):
    resp = client.post(
        "/cancel/nonexistent",
        headers={"x-arlo-internal-token": "test-token"},
    )
    assert resp.status_code == 404
    assert resp.json()["cancelled"] is False
