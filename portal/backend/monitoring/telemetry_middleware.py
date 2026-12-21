"""Pure ASGI middleware that reports request metadata to PRECURSOR AI.

Safety properties:
* Only the matched route TEMPLATE (scope["route"].path), method, status code
  and duration are reported. Raw paths, query strings, headers, cookies and
  bodies are never read.
* ``send`` messages are forwarded untouched and immediately (streaming is
  preserved); ``receive`` is not wrapped at all.
* Telemetry is scheduled only after the inner application returns normally
  AND this middleware observed an ``http.response.start`` message. Exceptions
  that escape the inner application are re-raised untouched and never
  reported (the outer ServerErrorMiddleware produces that response).
* Telemetry is never awaited by the request. Any telemetry-side error is
  contained here.
* Disabled by default: ``send_telemetry`` does nothing unless
  PRECURSOR_AI_ENABLED=true.
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone

from monitoring.precursor_client import send_telemetry

__all__ = ["TelemetryMiddleware"]

logger = logging.getLogger("lignin.telemetry_middleware")

EXCLUDED_ROUTES = frozenset({"/", "/api/health", "/docs", "/redoc", "/openapi.json"})
MAX_PENDING_TASKS = 1000  # drop events instead of growing without bound

# Strong references so in-flight tasks are not garbage-collected.
_background_tasks: set[asyncio.Task] = set()


def _task_done(task: asyncio.Task) -> None:
    _background_tasks.discard(task)
    try:
        if not task.cancelled():
            task.exception()  # mark as retrieved; avoids "never retrieved" noise
    except Exception:
        pass


def _matched_route_template(scope: dict) -> str | None:
    """Return the matched route template, or None if it can't be safely identified."""
    path = getattr(scope.get("route"), "path", None)
    if isinstance(path, str) and path.startswith("/"):
        return path
    return None


def _report(scope: dict, status_code: int | None, started: float) -> None:
    """Schedule one telemetry event. Never raises."""
    try:
        if status_code is None or status_code == 404:
            return
        route = _matched_route_template(scope)
        if route is None or route in EXCLUDED_ROUTES:
            return
        if len(_background_tasks) >= MAX_PENDING_TASKS:
            return

        coro = send_telemetry(
            route=route,
            method=str(scope.get("method", "")),
            status_code=status_code,
            duration_ms=(time.perf_counter() - started) * 1000.0,
            timestamp=datetime.now(timezone.utc),
        )
        try:
            task = asyncio.create_task(coro)
        except Exception:
            coro.close()
            raise
        _background_tasks.add(task)
        task.add_done_callback(_task_done)
    except Exception as exc:  # noqa: BLE001 - telemetry must never affect Lignin
        logger.debug("telemetry scheduling failed (%s)", type(exc).__name__)


class TelemetryMiddleware:
    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = time.perf_counter()
        status_code: int | None = None

        async def send_wrapper(message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        # If this raises, the exception propagates untouched and nothing is reported.
        await self.app(scope, receive, send_wrapper)

        # Reached only when the inner app completed normally.
        _report(scope, status_code, started)
