"""File browser endpoints — list, read, stat, upload, delete, move, search."""

from __future__ import annotations

import mimetypes
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, File, Form
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from .tools.files import FORBIDDEN_PATH_PREFIXES

MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB
MAX_SEARCH_RESULTS = 500
MAX_DEPTH = 5
CHUNK_SIZE = 64 * 1024  # 64 KB

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")

file_router = APIRouter(prefix="/files", tags=["files"])


def _get_workspace_dir(request: Request) -> str:
    return request.app.state.workspace_dir


def _verify_token(request: Request) -> None:
    token = request.headers.get("x-arlo-internal-token")
    if token != request.app.state.internal_token:
        raise HTTPException(status_code=401, detail="Unauthorized")


def resolve_safe_path(workspace_dir: str, relative_path: str) -> Path:
    """Resolve a relative path within the workspace, rejecting escapes."""
    if _CONTROL_CHAR_RE.search(relative_path):
        raise HTTPException(status_code=403, detail="Path contains invalid characters")

    workspace = Path(workspace_dir).resolve()
    target = (workspace / relative_path).resolve()

    if not (target == workspace or str(target).startswith(str(workspace) + os.sep)):
        raise HTTPException(status_code=403, detail="Path is outside workspace")

    target_str = str(target)
    for prefix in FORBIDDEN_PATH_PREFIXES:
        if target_str.startswith(prefix):
            raise HTTPException(status_code=403, detail="Path is forbidden")

    return target


def _entry_info(p: Path, workspace: Path) -> dict[str, Any]:
    """Build a file/directory entry dict."""
    stat = p.stat()
    return {
        "name": p.name,
        "path": str(p.relative_to(workspace)),
        "type": "directory" if p.is_dir() else "file",
        "size": stat.st_size if p.is_file() else 0,
        "modifiedAt": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
    }


def _list_recursive(base: Path, workspace: Path, current_depth: int, max_depth: int) -> list[dict[str, Any]]:
    """List entries recursively up to max_depth."""
    entries: list[dict[str, Any]] = []
    try:
        for child in sorted(base.iterdir()):
            entries.append(_entry_info(child, workspace))
            if child.is_dir() and current_depth < max_depth:
                entries.extend(_list_recursive(child, workspace, current_depth + 1, max_depth))
    except PermissionError:
        pass
    return entries


@file_router.get("/list")
async def list_files(
    request: Request,
    path: str = "",
    depth: int = 1,
    _auth: None = Depends(_verify_token),
) -> list[dict[str, Any]]:
    workspace_dir = _get_workspace_dir(request)
    target = resolve_safe_path(workspace_dir, path)

    if not target.exists():
        raise HTTPException(status_code=404, detail="Path not found")
    if not target.is_dir():
        raise HTTPException(status_code=400, detail="Path is not a directory")

    depth = max(1, min(depth, MAX_DEPTH))
    workspace = Path(workspace_dir).resolve()
    return _list_recursive(target, workspace, 1, depth)


@file_router.get("/read")
async def read_file(
    request: Request,
    path: str,
    _auth: None = Depends(_verify_token),
) -> StreamingResponse:
    workspace_dir = _get_workspace_dir(request)
    target = resolve_safe_path(workspace_dir, path)

    if not target.exists():
        raise HTTPException(status_code=404, detail="File not found")
    if not target.is_file():
        raise HTTPException(status_code=400, detail="Path is not a file")

    content_type, _ = mimetypes.guess_type(str(target))
    if content_type is None:
        content_type = "application/octet-stream"

    file_size = target.stat().st_size

    def iter_file():
        with open(target, "rb") as f:
            while chunk := f.read(CHUNK_SIZE):
                yield chunk

    return StreamingResponse(
        iter_file(),
        media_type=content_type,
        headers={
            "Content-Disposition": f'inline; filename="{target.name}"',
            "Content-Length": str(file_size),
        },
    )


@file_router.get("/stat")
async def stat_file(
    request: Request,
    path: str,
    _auth: None = Depends(_verify_token),
) -> dict[str, Any]:
    workspace_dir = _get_workspace_dir(request)
    target = resolve_safe_path(workspace_dir, path)

    if not target.exists():
        raise HTTPException(status_code=404, detail="Path not found")

    stat = target.stat()
    workspace = Path(workspace_dir).resolve()

    return {
        "name": target.name,
        "path": str(target.relative_to(workspace)),
        "type": "directory" if target.is_dir() else "file",
        "size": stat.st_size if target.is_file() else 0,
        "modifiedAt": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        "createdAt": datetime.fromtimestamp(stat.st_ctime, tz=timezone.utc).isoformat(),
    }


@file_router.post("/upload")
async def upload_file(
    request: Request,
    file: UploadFile = File(...),
    path: str = Form(""),
    _auth: None = Depends(_verify_token),
) -> dict[str, Any]:
    workspace_dir = _get_workspace_dir(request)

    # Sanitize filename
    filename = file.filename or "upload"
    filename = _CONTROL_CHAR_RE.sub("", filename)
    if not filename:
        filename = "upload"

    # Determine target path
    if path:
        target = resolve_safe_path(workspace_dir, path)
        # If path points to a directory, put file inside it
        if target.exists() and target.is_dir():
            target = resolve_safe_path(workspace_dir, os.path.join(path, filename))
    else:
        target = resolve_safe_path(workspace_dir, filename)

    # Check content-length header if available
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File too large (max 50MB)")

    # Create parent directories
    target.parent.mkdir(parents=True, exist_ok=True)

    # Stream to disk with size enforcement
    total_bytes = 0
    with open(target, "wb") as f:
        while chunk := await file.read(CHUNK_SIZE):
            total_bytes += len(chunk)
            if total_bytes > MAX_FILE_SIZE:
                f.close()
                target.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="File too large (max 50MB)")
            f.write(chunk)

    workspace = Path(workspace_dir).resolve()
    return {
        "path": str(target.relative_to(workspace)),
        "name": target.name,
        "size": total_bytes,
    }


@file_router.delete("/delete")
async def delete_file(
    request: Request,
    path: str,
    recursive: bool = False,
    _auth: None = Depends(_verify_token),
) -> dict[str, Any]:
    workspace_dir = _get_workspace_dir(request)
    target = resolve_safe_path(workspace_dir, path)

    if not target.exists():
        raise HTTPException(status_code=404, detail="Path not found")

    # Don't allow deleting workspace root
    workspace = Path(workspace_dir).resolve()
    if target == workspace:
        raise HTTPException(status_code=403, detail="Cannot delete workspace root")

    if target.is_dir():
        if not recursive and any(target.iterdir()):
            raise HTTPException(
                status_code=400,
                detail="Directory is not empty. Set recursive=true to delete.",
            )
        shutil.rmtree(target)
    else:
        target.unlink()

    return {
        "deleted": True,
        "path": str(target.relative_to(workspace)),
    }


class MkdirRequest(BaseModel):
    path: str


@file_router.post("/mkdir")
async def make_directory(
    request: Request,
    body: MkdirRequest,
    _auth: None = Depends(_verify_token),
) -> dict[str, Any]:
    workspace_dir = _get_workspace_dir(request)
    target = resolve_safe_path(workspace_dir, body.path)

    if target.exists():
        raise HTTPException(status_code=409, detail="Path already exists")

    target.mkdir(parents=True, exist_ok=False)

    workspace = Path(workspace_dir).resolve()
    return {
        "created": True,
        "path": str(target.relative_to(workspace)),
        "name": target.name,
    }


class MoveRequest(BaseModel):
    source: str
    destination: str


@file_router.post("/move")
async def move_file(
    request: Request,
    body: MoveRequest,
    _auth: None = Depends(_verify_token),
) -> dict[str, Any]:
    workspace_dir = _get_workspace_dir(request)
    workspace = Path(workspace_dir).resolve()

    resolved_src = resolve_safe_path(workspace_dir, body.source)
    resolved_dest = resolve_safe_path(workspace_dir, body.destination)

    if not resolved_src.exists():
        raise HTTPException(status_code=404, detail="Source path not found")

    if resolved_src == workspace:
        raise HTTPException(status_code=403, detail="Cannot move workspace root")

    # Prevent moving a directory into itself
    if resolved_dest == resolved_src or str(resolved_dest).startswith(str(resolved_src) + os.sep):
        raise HTTPException(status_code=403, detail="Cannot move a directory into itself")

    if resolved_dest.exists():
        raise HTTPException(status_code=409, detail="Destination already exists")

    resolved_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(resolved_src), str(resolved_dest))

    return {
        "moved": True,
        "source": str(resolved_src.relative_to(workspace)) if resolved_src != workspace else "",
        "destination": str(resolved_dest.relative_to(workspace)),
    }


@file_router.get("/search")
async def search_files(
    request: Request,
    pattern: str,
    path: str = "",
    _auth: None = Depends(_verify_token),
) -> list[dict[str, Any]]:
    workspace_dir = _get_workspace_dir(request)
    base = resolve_safe_path(workspace_dir, path)

    if not base.exists() or not base.is_dir():
        raise HTTPException(status_code=404, detail="Search path not found")

    workspace = Path(workspace_dir).resolve()
    results: list[dict[str, Any]] = []

    for match in base.rglob(pattern):
        try:
            results.append(_entry_info(match, workspace))
        except (OSError, PermissionError):
            continue
        if len(results) >= MAX_SEARCH_RESULTS:
            break

    return results
