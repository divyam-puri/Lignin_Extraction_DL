"""Fire-and-forget telemetry client for PRECURSOR AI.

This module sends one metadata-only telemetry event per call to PRECURSOR AI
(``POST {PRECURSOR_AI_URL}/api/v1/telemetry``). It is designed so that it can
never harm the host (Lignin) application:

* **Disabled by default.** Nothing is sent unless ``PRECURSOR_AI_ENABLED`` is
  explicitly ``true``.
* **Never raises.** Every failure (bad configuration, invalid input, connection
  errors, timeouts, unexpected responses, bugs) is swallowed and reported as a
  ``False`` return value. The only exception that is deliberately *not*
  swallowed is ``asyncio.CancelledError``, because suppressing task
  cancellation would break asyncio itself.
* **Short timeout.** Defaults to 2 seconds, never more than 10.
* **No storage.** Nothing is written to disk or to MongoDB, and no state is
  kept except a timestamp used to rate-limit warning logs.
* **Metadata only.** Only the seven fields PRECURSOR AI expects are sent. No
  request/response bodies, headers, cookies, tokens, credentials or query
  strings ever pass through this module.
* **Quiet, safe logging.** Log messages are fixed strings plus, at most, an
  exception class name or an HTTP status code. URLs, payloads and exception
  messages are never logged (URLs can embed credentials). Warnings are limited
  to one per minute so an outage of PRECURSOR AI cannot flood Lignin's logs.

Environment variables
---------------------
``PRECURSOR_AI_ENABLED``
    Must be ``true`` (case-insensitive) to send anything. Default: disabled.
``PRECURSOR_AI_URL``
    Base URL of PRECURSOR AI, e.g. ``http://127.0.0.1:8000``. Only a scheme
    (``http`` or ``https``), a hostname and an optional port are accepted; the
    path must be empty or ``/``. URLs containing embedded credentials
    (``user:password@host``), a non-root path (``/prefix``), a query string
    (``?...``) or a fragment (``#...``) are rejected and nothing is sent.
``PRECURSOR_APPLICATION_ID``
    Application name reported to PRECURSOR AI, e.g. ``lignin-portal``.
``APP_ENV``
    Deployment environment, e.g. ``development`` or ``production``.
``PRECURSOR_AI_TIMEOUT_SECONDS`` (optional)
    Total per-request timeout. Default ``2.0``; values outside (0, 10] fall back
    to the default.

Route privacy: templates only
-----------------------------
``route`` MUST be a **route template**, i.e. the pattern the framework matched,
such as ``/api/lignin/samples/{sample_id}``. It must NEVER be the concrete
request path or URL, such as ``/api/lignin/samples/64f1a2b3c4d5e6f7a8b9c0d1``
or ``/users/jane@example.com/reports``, because concrete paths can contain
user-specific identifiers (database ids, e-mail addresses, usernames, tokens)
that must not leave the Lignin application.

* Do not pass ``request.url``, ``request.url.path`` or ``str(request.url)``.
* Do obtain the template from the matched route, e.g.
  ``request.scope["route"].path`` in FastAPI/Starlette. If no route matched
  (404), skip the event or use a fixed placeholder such as ``/{unmatched}``
  rather than the raw path.
* This module never builds a route itself and never sends a raw URL.

As a last line of defence (not a substitute for the rules above) the client
drops the event if the route has a query string/fragment (these are stripped
first), or contains a path segment that looks like a concrete identifier: an
all-digit segment, a UUID, a long hexadecimal string (including 24-character
MongoDB ObjectIds) or anything containing ``@``. This check is a best-effort
heuristic: it cannot recognise every identifier (for example a username used
as a path segment), so correct use of templates by the caller remains
essential.

Future usage (not wired in yet)
-------------------------------
Call it *after* the response has been produced and *without* making the user
wait for it, e.g. from a later middleware::

    asyncio.create_task(send_telemetry(
        route="/api/lignin/samples/{sample_id}",   # matched route TEMPLATE
        method=request.method,
        status_code=response.status_code,
        duration_ms=(time.perf_counter() - start) * 1000,
    ))

(or via Starlette/FastAPI ``BackgroundTask``). Keep a reference to tasks created
with ``create_task`` so they are not garbage-collected mid-flight.
"""
from __future__ import annotations

import logging
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

import httpx

__all__ = ["send_telemetry"]

logger = logging.getLogger("lignin.precursor_client")

TELEMETRY_PATH = "/api/v1/telemetry"
DEFAULT_TIMEOUT_SECONDS = 2.0
MAX_TIMEOUT_SECONDS = 10.0
MAX_ROUTE_LENGTH = 256
MAX_DURATION_MS = 3_600_000
_WARNING_INTERVAL_SECONDS = 60.0

_VALID_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})
_APPLICATION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ENVIRONMENT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_ROUTE_FORBIDDEN_RE = re.compile(r"[\s\x00-\x1f\x7f]")
_URL_FORBIDDEN_RE = re.compile(r"[\s\x00-\x1f\x7f]")

# Best-effort detection of concrete identifiers in a route segment (see module docstring).
_DIGITS_ONLY_RE = re.compile(r"^\d+$")
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_LONG_HEX_RE = re.compile(r"^[0-9a-fA-F]{16,}$")  # also covers 24-char MongoDB ObjectIds

_last_warning_at: float | None = None


@dataclass(frozen=True)
class _Config:
    endpoint: str
    application_id: str
    environment: str
    timeout_seconds: float


def _warn(message: str, *args: object) -> None:
    """Log a warning at most once per ``_WARNING_INTERVAL_SECONDS``.

    Callers must only pass non-sensitive values (status codes, exception class
    names, setting names).
    """
    global _last_warning_at
    try:
        now = time.monotonic()
        if _last_warning_at is not None and now - _last_warning_at < _WARNING_INTERVAL_SECONDS:
            return
        _last_warning_at = now
        logger.warning(message, *args)
    except Exception:  # logging must never be able to break the caller
        pass


def _validated_base_url(raw: str) -> str | None:
    """Return a safe base URL, or ``None`` if ``raw`` must be rejected.

    Accepts only ``http``/``https`` URLs consisting of a host and an optional
    port, with an empty path or ``/``. Rejects embedded credentials, non-root
    paths, query strings, fragments, whitespace/control characters and invalid
    ports. A trailing slash is removed.
    """
    value = raw.strip()
    if not value or "?" in value or "#" in value or _URL_FORBIDDEN_RE.search(value):
        return None
    try:
        parts = urlsplit(value)
        _ = parts.port  # raises ValueError for an invalid port
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    if "@" in parts.netloc or parts.username is not None or parts.password is not None:
        return None
    if parts.query or parts.fragment:
        return None
    if parts.path not in ("", "/"):
        return None
    return value.rstrip("/")


def _looks_like_identifier(segment: str) -> bool:
    """Heuristic: does this path segment look like a concrete, user-specific identifier?"""
    return bool(
        "@" in segment
        or _DIGITS_ONLY_RE.match(segment)
        or _UUID_RE.match(segment)
        or _LONG_HEX_RE.match(segment)
    )


def _load_config() -> _Config | None:
    """Read configuration from the environment.

    Returns ``None`` when the client is disabled or misconfigured. Values are
    never included in log messages; only the *name* of the bad setting is.
    """
    if os.getenv("PRECURSOR_AI_ENABLED", "").strip().lower() != "true":
        return None  # disabled by default: stay completely silent

    base_url = _validated_base_url(os.getenv("PRECURSOR_AI_URL", ""))
    if base_url is None:
        # The value is never logged: even an invalid URL may embed credentials.
        _warn(
            "PRECURSOR AI telemetry skipped: PRECURSOR_AI_URL is missing or invalid "
            "(must be an http/https URL with only a host and optional port: "
            "no credentials, path, query string or fragment)"
        )
        return None

    application_id = os.getenv("PRECURSOR_APPLICATION_ID", "").strip()
    if not _APPLICATION_ID_RE.match(application_id):
        _warn("PRECURSOR AI telemetry skipped: PRECURSOR_APPLICATION_ID is missing or invalid")
        return None

    environment = os.getenv("APP_ENV", "").strip().lower()
    if not _ENVIRONMENT_RE.match(environment):
        _warn("PRECURSOR AI telemetry skipped: APP_ENV is missing or invalid")
        return None

    timeout = DEFAULT_TIMEOUT_SECONDS
    raw_timeout = os.getenv("PRECURSOR_AI_TIMEOUT_SECONDS", "").strip()
    if raw_timeout:
        try:
            candidate = float(raw_timeout)
            if math.isfinite(candidate) and 0 < candidate <= MAX_TIMEOUT_SECONDS:
                timeout = candidate
        except ValueError:
            pass  # keep the default

    return _Config(
        endpoint=base_url + TELEMETRY_PATH,
        application_id=application_id,
        environment=environment,
        timeout_seconds=timeout,
    )


def _build_payload(
    config: _Config,
    *,
    route: str,
    method: str,
    status_code: int,
    duration_ms: float,
    timestamp: datetime | None,
) -> dict[str, Any] | None:
    """Validate/normalise the event. Returns ``None`` if it cannot be sent safely."""
    # Defensive: drop any query string / fragment so sensitive parameters can never leave.
    clean_route = str(route).split("?", 1)[0].split("#", 1)[0].strip()
    if (
        not clean_route.startswith("/")
        or len(clean_route) > MAX_ROUTE_LENGTH
        or _ROUTE_FORBIDDEN_RE.search(clean_route)
    ):
        return None

    # Routes must be templates ("/samples/{sample_id}"), never concrete paths.
    if any(_looks_like_identifier(segment) for segment in clean_route.split("/") if segment):
        return None

    clean_method = str(method).strip().upper()
    if clean_method not in _VALID_METHODS:
        return None

    if isinstance(status_code, bool) or not isinstance(status_code, int) or not 100 <= status_code <= 599:
        return None

    try:
        duration = float(duration_ms)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(duration) or not 0 <= duration <= MAX_DURATION_MS:
        return None

    moment = timestamp if timestamp is not None else datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)  # naive datetimes are assumed to be UTC
    moment = moment.astimezone(timezone.utc)

    return {
        "application_id": config.application_id,
        "timestamp": moment.isoformat(),
        "route": clean_route,
        "method": clean_method,
        "status_code": status_code,
        "duration_ms": duration,
        "environment": config.environment,
    }


async def send_telemetry(
    *,
    route: str,
    method: str,
    status_code: int,
    duration_ms: float,
    timestamp: datetime | None = None,
) -> bool:
    """Send one telemetry event to PRECURSOR AI. Never raises.

    Args:
        route: The matched route **template**, e.g.
            ``"/api/lignin/samples/{sample_id}"``. Never pass a concrete
            request path or URL (no ids, e-mail addresses, usernames or
            tokens). Query strings/fragments are stripped defensively, and
            events whose route contains an identifier-like segment (digits,
            UUID, long hex/ObjectId, ``@``) are dropped. See the module
            docstring, "Route privacy".
        method: HTTP method, e.g. ``"GET"``.
        status_code: HTTP status code of the response (100-599).
        duration_ms: Time taken to produce the response, in milliseconds.
        timestamp: When the request completed. Defaults to now (UTC); naive
            datetimes are treated as UTC.

    Returns:
        ``True`` only if PRECURSOR AI accepted the event (HTTP 202). ``False``
        means the event was not delivered for any reason (client disabled,
        misconfigured, invalid input, network problem, unexpected response).
        Callers should normally ignore the return value.
    """
    try:
        config = _load_config()
        if config is None:
            return False

        payload = _build_payload(
            config,
            route=route,
            method=method,
            status_code=status_code,
            duration_ms=duration_ms,
            timestamp=timestamp,
        )
        if payload is None:
            _warn(
                "PRECURSOR AI telemetry skipped: event failed local validation "
                "(route must be a route template without identifiers)"
            )
            return False

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(config.timeout_seconds),
            follow_redirects=False,
        ) as client:
            response = await client.post(config.endpoint, json=payload)

        if response.status_code == 202:
            return True

        # The response body is deliberately never read or logged.
        _warn("PRECURSOR AI returned unexpected HTTP status %s; telemetry dropped", response.status_code)
        return False

    except httpx.TimeoutException:
        _warn("PRECURSOR AI telemetry timed out; telemetry dropped")
    except httpx.HTTPError as exc:
        # Only the class name is logged: httpx messages can contain the URL.
        _warn("PRECURSOR AI telemetry failed (%s); telemetry dropped", type(exc).__name__)
    except Exception as exc:  # noqa: BLE001 - this function must never raise
        _warn("PRECURSOR AI telemetry hit an unexpected error (%s); telemetry dropped", type(exc).__name__)
    return False
