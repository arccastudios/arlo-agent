"""Tests for file browser endpoints."""

import os

import pytest
from fastapi.testclient import TestClient

from arlo_runtime.executor import TwoSlotExecutor
from arlo_runtime.server import create_app

TOKEN = "test-token"
HEADERS = {"x-arlo-internal-token": TOKEN}


@pytest.fixture
def workspace(tmp_path):
    """Create a workspace with some test files."""
    (tmp_path / "hello.txt").write_text("Hello, world!")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "report.md").write_text("# Report\nSome data.")
    (tmp_path / "data" / "notes.md").write_text("Notes here.")
    (tmp_path / "data" / "nested").mkdir()
    (tmp_path / "data" / "nested" / "deep.txt").write_text("deep file")
    return tmp_path


@pytest.fixture
def client(workspace):
    executor = TwoSlotExecutor()

    async def on_execute(data):
        pass

    app = create_app(
        internal_token=TOKEN,
        executor=executor,
        on_execute=on_execute,
        workspace_dir=str(workspace),
    )
    return TestClient(app)


# --- Auth ---

def test_missing_auth_returns_401(client):
    resp = client.get("/files/list")
    assert resp.status_code == 401


def test_wrong_token_returns_401(client):
    resp = client.get("/files/list", headers={"x-arlo-internal-token": "bad"})
    assert resp.status_code == 401


# --- List ---

def test_list_root(client):
    resp = client.get("/files/list", headers=HEADERS)
    assert resp.status_code == 200
    entries = resp.json()
    names = {e["name"] for e in entries}
    assert "hello.txt" in names
    assert "data" in names
    for e in entries:
        assert "name" in e
        assert "path" in e
        assert "type" in e
        assert "size" in e
        assert "modifiedAt" in e


def test_list_subdirectory(client):
    resp = client.get("/files/list", params={"path": "data"}, headers=HEADERS)
    assert resp.status_code == 200
    names = {e["name"] for e in resp.json()}
    assert "report.md" in names
    assert "notes.md" in names
    assert "nested" in names


def test_list_depth_2(client):
    resp = client.get("/files/list", params={"path": "data", "depth": 2}, headers=HEADERS)
    assert resp.status_code == 200
    paths = {e["path"] for e in resp.json()}
    assert any("nested" in p and "deep.txt" in p for p in paths)


def test_list_nonexistent_returns_404(client):
    resp = client.get("/files/list", params={"path": "nope"}, headers=HEADERS)
    assert resp.status_code == 404


# --- Read ---

def test_read_file(client):
    resp = client.get("/files/read", params={"path": "hello.txt"}, headers=HEADERS)
    assert resp.status_code == 200
    assert resp.text == "Hello, world!"
    assert "text/plain" in resp.headers.get("content-type", "")
    assert resp.headers.get("content-disposition") == 'inline; filename="hello.txt"'


def test_read_nonexistent_returns_404(client):
    resp = client.get("/files/read", params={"path": "nope.txt"}, headers=HEADERS)
    assert resp.status_code == 404


def test_read_directory_returns_400(client):
    resp = client.get("/files/read", params={"path": "data"}, headers=HEADERS)
    assert resp.status_code == 400


# --- Stat ---

def test_stat_file(client):
    resp = client.get("/files/stat", params={"path": "hello.txt"}, headers=HEADERS)
    assert resp.status_code == 200
    data = resp.json()
    assert data["name"] == "hello.txt"
    assert data["type"] == "file"
    assert data["size"] == 13  # len("Hello, world!")
    assert "modifiedAt" in data
    assert "createdAt" in data


def test_stat_directory(client):
    resp = client.get("/files/stat", params={"path": "data"}, headers=HEADERS)
    assert resp.status_code == 200
    data = resp.json()
    assert data["type"] == "directory"


def test_stat_nonexistent_returns_404(client):
    resp = client.get("/files/stat", params={"path": "nope"}, headers=HEADERS)
    assert resp.status_code == 404


# --- Upload ---

def test_upload_file(client, workspace):
    resp = client.post(
        "/files/upload",
        data={"path": ""},
        files={"file": ("test.txt", b"uploaded content", "text/plain")},
        headers=HEADERS,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["name"] == "test.txt"
    assert data["size"] == len(b"uploaded content")
    assert (workspace / "test.txt").read_text() == "uploaded content"


def test_upload_to_subdirectory(client, workspace):
    resp = client.post(
        "/files/upload",
        data={"path": "data"},
        files={"file": ("new.txt", b"new content", "text/plain")},
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert (workspace / "data" / "new.txt").exists()


def test_upload_creates_parent_dirs(client, workspace):
    resp = client.post(
        "/files/upload",
        data={"path": "new_dir/sub/file.txt"},
        files={"file": ("file.txt", b"content", "text/plain")},
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert (workspace / "new_dir" / "sub" / "file.txt").exists()


# --- Delete ---

def test_delete_file(client, workspace):
    assert (workspace / "hello.txt").exists()
    resp = client.delete("/files/delete", params={"path": "hello.txt"}, headers=HEADERS)
    assert resp.status_code == 200
    assert resp.json()["deleted"] is True
    assert not (workspace / "hello.txt").exists()


def test_delete_nonempty_dir_without_recursive_returns_400(client):
    resp = client.delete("/files/delete", params={"path": "data"}, headers=HEADERS)
    assert resp.status_code == 400


def test_delete_nonempty_dir_with_recursive(client, workspace):
    resp = client.delete(
        "/files/delete",
        params={"path": "data", "recursive": "true"},
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert not (workspace / "data").exists()


def test_delete_nonexistent_returns_404(client):
    resp = client.delete("/files/delete", params={"path": "nope"}, headers=HEADERS)
    assert resp.status_code == 404


# --- Search ---

def test_search_glob(client):
    resp = client.get("/files/search", params={"pattern": "*.md"}, headers=HEADERS)
    assert resp.status_code == 200
    entries = resp.json()
    names = {e["name"] for e in entries}
    assert "report.md" in names
    assert "notes.md" in names


def test_search_with_path(client):
    resp = client.get(
        "/files/search",
        params={"pattern": "*.txt", "path": "data"},
        headers=HEADERS,
    )
    assert resp.status_code == 200
    names = {e["name"] for e in resp.json()}
    assert "deep.txt" in names
    assert "hello.txt" not in names


def test_search_capped_at_500(client, workspace):
    # Create 510 files
    bulk = workspace / "bulk"
    bulk.mkdir()
    for i in range(510):
        (bulk / f"file_{i:04d}.txt").write_text(f"content {i}")

    resp = client.get(
        "/files/search",
        params={"pattern": "*.txt", "path": "bulk"},
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert len(resp.json()) == 500


# --- Path traversal ---

def test_path_traversal_rejected(client):
    resp = client.get(
        "/files/list",
        params={"path": "../../etc"},
        headers=HEADERS,
    )
    assert resp.status_code == 403


def test_null_byte_path_rejected(client):
    resp = client.get(
        "/files/list",
        params={"path": "test\x00file"},
        headers=HEADERS,
    )
    assert resp.status_code == 403
