"""FastAPI HTTP server — /health, /execute, /cancel, and /metrics endpoints."""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from .executor import TwoSlotExecutor
from .file_routes import file_router


def create_app(
    *,
    internal_token: str,
    executor: TwoSlotExecutor,
    on_execute: Callable[[dict[str, Any]], Awaitable[None]],
    workspace_dir: str = "/tmp/arlo-workspace",
) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None)
    app.state.internal_token = internal_token
    app.state.workspace_dir = workspace_dir
    app.include_router(file_router)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "slots": executor.status()}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/execute")
    async def execute(
        request: Request,
        x_arlo_internal_token: str | None = Header(default=None),
    ) -> JSONResponse:
        if x_arlo_internal_token != internal_token:
            raise HTTPException(status_code=401, detail="Unauthorized")

        try:
            body: dict[str, Any] = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON body")

        run_id = body.get("runId") or body.get("run_id")
        if not run_id or not isinstance(run_id, str):
            raise HTTPException(
                status_code=400, detail="Missing required field: runId"
            )

        accepted, status_code = await executor.submit(body, on_execute)

        if accepted:
            return JSONResponse(
                status_code=status_code,
                content={"accepted": True, "runId": run_id},
            )

        return JSONResponse(
            status_code=status_code,
            content={"accepted": False, "error": "Runtime is busy"},
        )

    @app.post("/cancel/{run_id}")
    async def cancel_run(
        run_id: str,
        x_arlo_internal_token: str | None = Header(default=None),
    ) -> JSONResponse:
        if x_arlo_internal_token != internal_token:
            raise HTTPException(status_code=401, detail="Unauthorized")

        found = executor.cancel(run_id)
        if found:
            return JSONResponse(
                status_code=200,
                content={"cancelled": True, "runId": run_id},
            )

        return JSONResponse(
            status_code=404,
            content={"cancelled": False, "error": "Run not found"},
        )

    return app
