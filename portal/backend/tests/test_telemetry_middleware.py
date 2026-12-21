"""Focused tests for monitoring.telemetry_middleware."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from monitoring import telemetry_middleware as tm
from monitoring.telemetry_middleware import TelemetryMiddleware

OBJECT_ID = "64f1a2b3c4d5e6f7a8b9c0d1"


def make_app() -> FastAPI:
    app = FastAPI()

    @app.get("/")
    async def root():
        return {"ok": True}

    @app.get("/api/health")
    async def health():
        return {"ok": True}

    @app.get("/api/samples/{sample_id}")
    async def sample(sample_id: str):
        return {"id": sample_id}

    @app.get("/api/missing/{item_id}")
    async def missing(item_id: str):
        raise HTTPException(status_code=404, detail="nope")

    @app.get("/api/fail")
    async def fail():
        # Ordinary HTTP 500 returned by the endpoint (handled inside the app).
        raise HTTPException(status_code=500, detail="server said no")

    @app.get("/api/fail-json")
    async def fail_json():
        return JSONResponse({"error": "x"}, status_code=500)

    @app.get("/api/boom")
    async def boom():
        # Unhandled exception that escapes the inner application.
        raise RuntimeError("boom")

    @app.get("/api/stream")
    async def stream():
        async def gen():
            for i in range(3):
                yield f"chunk{i};".encode()

        return StreamingResponse(gen())

    app.add_middleware(TelemetryMiddleware)
    return app


async def drain() -> None:
    pending = list(tm._background_tasks)
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    await asyncio.sleep(0)


def fetch(path: str):
    """Run one GET through the app; returns the response or the raised exception."""

    async def go():
        transport = httpx.ASGITransport(app=make_app())
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            try:
                result = await client.get(path)
            except Exception as exc:  # noqa: BLE001
                result = exc
        await drain()
        return result

    return asyncio.run(go())


def mock_telemetry(**kwargs):
    return patch.object(tm, "send_telemetry", new=AsyncMock(return_value=True, **kwargs))


def test_reports_route_template_only():
    with mock_telemetry() as mock:
        response = fetch(f"/api/samples/{OBJECT_ID}?token=secret")
    assert response.status_code == 200
    mock.assert_called_once()
    kwargs = mock.call_args.kwargs
    assert set(kwargs) == {"route", "method", "status_code", "duration_ms", "timestamp"}
    assert kwargs["route"] == "/api/samples/{sample_id}"
    assert kwargs["method"] == "GET"
    assert kwargs["status_code"] == 200
    assert kwargs["duration_ms"] >= 0
    assert OBJECT_ID not in str(mock.call_args)
    assert "secret" not in str(mock.call_args)


@pytest.mark.parametrize("path", ["/", "/api/health", "/docs", "/redoc", "/openapi.json"])
def test_excluded_routes_not_reported(path):
    with mock_telemetry() as mock:
        response = fetch(path)
    assert response.status_code == 200
    mock.assert_not_called()


def test_unmatched_route_skipped():
    with mock_telemetry() as mock:
        response = fetch("/does/not/exist")
    assert response.status_code == 404
    mock.assert_not_called()


def test_matched_route_returning_404_skipped():
    with mock_telemetry() as mock:
        response = fetch("/api/missing/abc")
    assert response.status_code == 404
    mock.assert_not_called()


@pytest.mark.parametrize("path", ["/api/fail", "/api/fail-json"])
def test_endpoint_returned_500_is_reported(path):
    with mock_telemetry() as mock:
        response = fetch(path)
    assert response.status_code == 500
    mock.assert_called_once()
    expected_route = path
    assert mock.call_args.kwargs["route"] == expected_route
    assert mock.call_args.kwargs["status_code"] == 500


def test_unhandled_exception_propagates_and_is_not_reported():
    with mock_telemetry() as mock:
        result = fetch("/api/boom")
    assert isinstance(result, RuntimeError)
    mock.assert_not_called()
    assert tm._background_tasks == set()


def test_exception_after_response_start_is_not_reported():
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("died mid-stream")

    async def send(message):
        pass

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {"type": "http", "method": "GET", "route": SimpleNamespace(path="/x")}

    async def go():
        with pytest.raises(RuntimeError):
            await TelemetryMiddleware(app)(scope, receive, send)
        await drain()

    with mock_telemetry() as mock:
        asyncio.run(go())
    mock.assert_not_called()


def test_no_response_start_is_not_reported():
    async def app(scope, receive, send):
        return None  # returns without ever sending a response

    scope = {"type": "http", "method": "GET", "route": SimpleNamespace(path="/x")}

    async def go():
        await TelemetryMiddleware(app)(scope, None, None)
        await drain()

    with mock_telemetry() as mock:
        asyncio.run(go())
    mock.assert_not_called()


def test_streaming_body_intact():
    with mock_telemetry() as mock:
        response = fetch("/api/stream")
    assert response.content == b"chunk0;chunk1;chunk2;"
    mock.assert_called_once()
    assert mock.call_args.kwargs["route"] == "/api/stream"


def test_messages_forwarded_unchanged_and_unbuffered():
    events = []

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": [(b"x-a", b"1")]})
        events.append("start-sent")
        await send({"type": "http.response.body", "body": b"a", "more_body": True})
        events.append("chunk1-sent")
        await send({"type": "http.response.body", "body": b"b", "more_body": False})

    async def send(message):
        events.append(("down", message["type"], message.get("body")))

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {"type": "http", "method": "GET", "route": SimpleNamespace(path="/x")}

    async def go():
        await TelemetryMiddleware(app)(scope, receive, send)
        await drain()

    with mock_telemetry() as mock:
        asyncio.run(go())

    assert events == [
        ("down", "http.response.start", None),
        "start-sent",
        ("down", "http.response.body", b"a"),
        "chunk1-sent",
        ("down", "http.response.body", b"b"),
    ]
    mock.assert_called_once()
    assert mock.call_args.kwargs["route"] == "/x"


def test_non_http_scope_passthrough():
    seen = []

    async def app(scope, receive, send):
        seen.append(scope["type"])

    with mock_telemetry() as mock:
        asyncio.run(TelemetryMiddleware(app)({"type": "lifespan"}, None, None))
    assert seen == ["lifespan"]
    mock.assert_not_called()


def test_response_does_not_wait_for_slow_telemetry():
    """The HTTP response must complete while telemetry is still in flight."""

    async def go():
        entered = asyncio.Event()
        release = asyncio.Event()

        async def slow_send_telemetry(**kwargs):
            entered.set()
            await release.wait()  # blocks until the test releases it
            return True

        with patch.object(tm, "send_telemetry", new=slow_send_telemetry):
            transport = httpx.ASGITransport(app=make_app())
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # Would time out (raise) if the response waited for telemetry.
                response = await asyncio.wait_for(client.get("/api/samples/abc"), timeout=1.0)

            assert response.status_code == 200
            assert response.json() == {"id": "abc"}

            # Telemetry started but is still pending after the response completed.
            await asyncio.wait_for(entered.wait(), timeout=1.0)
            assert len(tm._background_tasks) == 1
            assert not release.is_set()

            release.set()
            await drain()
            assert tm._background_tasks == set()

    asyncio.run(go())


def test_telemetry_task_failure_does_not_affect_response():
    with mock_telemetry(side_effect=RuntimeError("telemetry down")):
        response = fetch("/api/samples/abc")
    assert response.status_code == 200
    assert response.json() == {"id": "abc"}


def test_synchronous_telemetry_error_does_not_affect_response():
    with patch.object(tm, "send_telemetry", new=Mock(side_effect=RuntimeError("sync fail"))):
        response = fetch("/api/samples/abc")
    assert response.status_code == 200


def test_task_references_cleaned_up():
    with mock_telemetry():
        fetch("/api/samples/abc")
    assert tm._background_tasks == set()


def test_pending_task_cap_drops_events():
    with mock_telemetry() as mock, patch.object(tm, "MAX_PENDING_TASKS", 0):
        response = fetch("/api/samples/abc")
    assert response.status_code == 200
    mock.assert_not_called()


def test_disabled_by_default_end_to_end(monkeypatch):
    monkeypatch.delenv("PRECURSOR_AI_ENABLED", raising=False)
    response = fetch("/api/samples/abc")  # real send_telemetry, no network
    assert response.status_code == 200
    assert tm._background_tasks == set()
