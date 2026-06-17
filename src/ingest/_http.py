"""Throttled HTTP session for SEC EDGAR requests.

SEC limits clients to 10 requests/second and requires a descriptive User-Agent that
identifies the caller with a real contact email. This module builds a
``requests.Session`` that enforces a client-side rate limit (a simple minimum-interval
throttle) and retries transient failures with exponential backoff.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import requests

# HTTP statuses worth retrying: rate limiting and transient server errors.
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


class _RateLimiter:
    """Thread-safe minimum-interval throttle.

    Enforces at most ``rate_per_sec`` calls per second by sleeping until at least
    ``1 / rate_per_sec`` seconds have elapsed since the previous call.
    """

    def __init__(self, rate_per_sec: float) -> None:
        if rate_per_sec <= 0:
            raise ValueError(f"rate_per_sec must be positive, got {rate_per_sec}")
        self._min_interval = 1.0 / rate_per_sec
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> None:
        """Block until the next request is allowed under the rate limit."""
        with self._lock:
            now = time.monotonic()
            sleep_for = self._min_interval - (now - self._last_call)
            if sleep_for > 0:
                time.sleep(sleep_for)
            self._last_call = time.monotonic()


class ThrottledSession:
    """A ``requests`` wrapper that rate-limits and retries SEC EDGAR calls.

    Args:
        user_agent: Descriptive User-Agent header (SEC requires a real contact email).
        rate_per_sec: Client-side request ceiling. Stay at or below the SEC limit of 10.
        timeout: Per-request timeout in seconds.
        max_retries: Number of retries for rate-limit / transient server errors.
    """

    def __init__(
        self,
        user_agent: str,
        rate_per_sec: float = 8.0,
        timeout: float = 30.0,
        max_retries: int = 5,
    ) -> None:
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self._limiter = _RateLimiter(rate_per_sec)
        self._timeout = timeout
        self._max_retries = max_retries

    def get(self, url: str, **kwargs: Any) -> requests.Response:
        """GET ``url`` with throttling and retry/backoff.

        Args:
            url: The URL to fetch.
            **kwargs: Extra arguments forwarded to ``requests.Session.get``.

        Returns:
            The successful ``requests.Response``.

        Raises:
            requests.HTTPError: If the response is a non-retryable error status, or if
                retries are exhausted on a retryable status.
            requests.RequestException: If the connection repeatedly fails.
        """
        kwargs.setdefault("timeout", self._timeout)
        last_exc: Exception | None = None

        for attempt in range(self._max_retries + 1):
            self._limiter.wait()
            try:
                resp = self._session.get(url, **kwargs)
            except requests.RequestException as exc:  # connection/timeout errors
                last_exc = exc
            else:
                if resp.status_code not in _RETRY_STATUSES:
                    resp.raise_for_status()
                    return resp
                last_exc = requests.HTTPError(f"{resp.status_code} for {url}", response=resp)

            if attempt < self._max_retries:
                time.sleep(2.0**attempt)  # exponential backoff: 1s, 2s, 4s, ...

        assert last_exc is not None
        raise last_exc

    def close(self) -> None:
        """Close the underlying session."""
        self._session.close()


def build_session(cfg: dict[str, Any]) -> ThrottledSession:
    """Build a :class:`ThrottledSession` from the ``edgar`` block of the config.

    Throttles one step below the configured SEC limit to keep a safety margin.
    """
    edgar = cfg["edgar"]
    limit = float(edgar["rate_limit_per_sec"])
    return ThrottledSession(
        user_agent=edgar["user_agent"],
        rate_per_sec=max(1.0, limit - 2.0),  # margin below the hard SEC ceiling
        timeout=float(edgar.get("timeout_seconds", 30)),
        max_retries=int(edgar.get("max_retries", 5)),
    )
