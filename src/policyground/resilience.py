"""Retry with exponential backoff and jitter for transient cloud errors (429, 5xx, timeouts)."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")
log = logging.getLogger(__name__)

TRANSIENT_NAMES = {"RateLimitError", "APITimeoutError", "APIConnectionError", "InternalServerError",
                   "ServiceRequestError", "ServiceResponseError", "TimeoutError"}


def is_transient(exc: Exception) -> bool:
    if type(exc).__name__ in TRANSIENT_NAMES:
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    return status in {408, 429, 500, 502, 503, 504}


def retry_after(exc: Exception) -> float | None:
    """Seconds the server asked us to wait (Retry-After / retry-after-ms headers), if any."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        if "retry-after-ms" in headers:
            return float(headers["retry-after-ms"]) / 1000
        if "retry-after" in headers:
            return float(headers["retry-after"])
    except (TypeError, ValueError):
        return None
    return None


def with_retry(fn: Callable[[], T], attempts: int = 6, base: float = 0.5, cap: float = 20.0,
               sleep: Callable[[float], None] = time.sleep, max_wait: float = 90.0) -> T:
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt == attempts or not is_transient(exc):
                raise
            delay = min(cap, base * 2 ** (attempt - 1)) * (0.5 + random.random() / 2)
            # A 429 says how long the quota window needs; retrying sooner just burns attempts.
            server = retry_after(exc)
            if server is not None:
                delay = min(max_wait, server + random.random())
            log.warning("transient error (%s), retry %d/%d in %.1fs",
                        type(exc).__name__, attempt, attempts, delay)
            sleep(delay)
    raise RuntimeError("unreachable")
