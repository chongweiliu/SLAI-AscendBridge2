"""Pace GitCode GET requests and coordinate retries across worker threads."""

from __future__ import annotations

import math
import urllib.request
from datetime import timezone
from email.utils import parsedate_to_datetime
from threading import Lock
from time import monotonic, sleep, time
from urllib.error import HTTPError
from urllib.parse import urlsplit

_MAX_BACKOFF_S = 30.0
_MAX_COOLDOWN_WAIT_S = 60.0


def _retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    if value.isascii() and value.isdecimal():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, when.timestamp() - time())
    except (OverflowError, ValueError, OSError):
        return None


class GitCodeRateLimiter:
    """Share one instance across callers to pace requests independently per host."""

    def __init__(self, min_interval: float, max_attempts: int = 3):
        if not math.isfinite(min_interval) or min_interval < 0:
            raise ValueError("min_interval must be finite and nonnegative")
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        self._min_interval = min_interval
        self._max_attempts = max_attempts
        self._lock = Lock()
        self._next_start: dict[str, float] = {}
        self._cooldown_until: dict[str, float] = {}

    def _wait_for_slot(self, host: str, scheme: str) -> None:
        while True:
            with self._lock:
                now = monotonic()
                cooldown = self._cooldown_until.get(host, now) - now
                if cooldown > _MAX_COOLDOWN_WAIT_S:
                    break
                remaining = max(self._next_start.get(host, now) - now, cooldown)
                if remaining <= 0:
                    self._next_start[host] = now + self._min_interval
                    return
            sleep(remaining)
        headers = {"Retry-After": str(math.ceil(cooldown))} if math.isfinite(cooldown) else {}
        deferred = HTTPError(f"{scheme}://{host}", 429, "GitCode request deferred by active Retry-After cooldown", headers, fp=None)
        deferred.close()
        raise deferred

    def open(self, request: urllib.request.Request, *, timeout: float = 30.0):
        """Open the original request, including any headers set by the caller."""
        url = urlsplit(request.full_url)
        host = url.hostname
        if request.get_method() != "GET" or url.scheme not in {"http", "https"} or not host:
            return urllib.request.urlopen(request, timeout=timeout)

        backoff = 1.0
        for attempt in range(1, self._max_attempts + 1):
            self._wait_for_slot(host, url.scheme)
            try:
                return urllib.request.urlopen(request, timeout=timeout)
            except HTTPError as exc:
                if exc.code != 429:
                    raise
                retry_after = _retry_after_seconds(exc.headers.get("Retry-After") if exc.headers else None)
                delay = backoff if retry_after is None else retry_after
                with self._lock:
                    now = monotonic()
                    cooldown_until = max(self._cooldown_until.get(host, now), now + delay)
                    self._cooldown_until[host] = cooldown_until
                if attempt == self._max_attempts or cooldown_until - now > _MAX_COOLDOWN_WAIT_S:
                    raise
                exc.close()
                backoff = min(_MAX_BACKOFF_S, backoff * 2)
