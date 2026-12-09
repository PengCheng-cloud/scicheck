"""Production guards for the public API: rate limiting, LLM budget, metrics.

Everything here is in-process and dependency-free, which is enough for a
single-container deployment. Behind several replicas you would move the
counters to Redis; the interfaces would stay the same.

Environment variables (all optional):
    SCICHECK_RATE_LIMIT        requests per client per minute on /verify (default 30, 0 = off)
    SCICHECK_LLM_DAILY_BUDGET  max LLM calls per UTC day (default 500, 0 = unlimited);
                               once spent, requests fall back to the offline rule verifier
    SCICHECK_TRUST_PROXY       "1" to read the client IP from X-Forwarded-For
                               (set it only when the app sits behind a reverse proxy)
    SCICHECK_API_TOKEN         if set, /verify requires "Authorization: Bearer <token>"
"""

from __future__ import annotations

import hmac
import os
import threading
import time
from collections import defaultdict, deque
from typing import Callable, Deque, Dict, Optional, Tuple


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


class RateLimiter:
    """Sliding-window limiter: at most `limit` hits per `window` seconds per key.

    Parameters:
        limit   allowed hits per window; 0 or less disables the limiter
        window  window length in seconds
        clock   time source (injected in tests)
    """

    def __init__(self, limit: int = 30, window: float = 60.0,
                 clock: Callable[[], float] = time.monotonic):
        self.limit = limit
        self.window = window
        self._clock = clock
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> Tuple[bool, int]:
        """Record one hit. Returns (allowed, seconds until the next free slot)."""
        if self.limit <= 0:
            return True, 0
        now = self._clock()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False, max(1, int(self.window - (now - q[0])) + 1)
            q.append(now)
            if len(self._hits) > 10_000:          # bound memory under many distinct clients
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]
            return True, 0


class DailyBudget:
    """Caps LLM calls per UTC day so a public demo cannot run up an unbounded bill."""

    def __init__(self, limit: int = 500, clock: Callable[[], float] = time.time):
        self.limit = limit
        self._clock = clock
        self._day = self._today()
        self._used = 0
        self._lock = threading.Lock()

    def _today(self) -> int:
        return int(self._clock() // 86400)

    def _roll(self) -> None:
        today = self._today()
        if today != self._day:
            self._day, self._used = today, 0

    def has_room(self) -> bool:
        if self.limit <= 0:
            return True
        with self._lock:
            self._roll()
            return self._used < self.limit

    def spend(self, calls: int) -> None:
        if calls > 0:
            with self._lock:
                self._roll()
                self._used += calls

    @property
    def used(self) -> int:
        with self._lock:
            self._roll()
            return self._used


_LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


class Metrics:
    """Minimal Prometheus-text metrics (counters + one latency histogram)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], float] = defaultdict(float)
        self._buckets = [0] * (len(_LATENCY_BUCKETS) + 1)
        self._lat_sum = 0.0
        self._lat_count = 0

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            self._counters[key] += value

    def observe_latency(self, seconds: float) -> None:
        with self._lock:
            for i, edge in enumerate(_LATENCY_BUCKETS):
                if seconds <= edge:
                    self._buckets[i] += 1
                    break
            else:
                self._buckets[-1] += 1
            self._lat_sum += seconds
            self._lat_count += 1

    def get(self, name: str, **labels: str) -> float:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            return self._counters.get(key, 0.0)

    def render(self) -> str:
        lines = []
        with self._lock:
            seen = set()
            for (name, labels), value in sorted(self._counters.items()):
                if name not in seen:
                    lines.append(f"# TYPE {name} counter")
                    seen.add(name)
                label_s = ",".join(f'{k}="{v}"' for k, v in labels)
                lines.append(f"{name}{{{label_s}}} {value:g}" if label_s else f"{name} {value:g}")
            lines.append("# TYPE scicheck_verify_latency_seconds histogram")
            running = 0
            for edge, n in zip(_LATENCY_BUCKETS, self._buckets):
                running += n
                lines.append(f'scicheck_verify_latency_seconds_bucket{{le="{edge:g}"}} {running}')
            running += self._buckets[-1]
            lines.append(f'scicheck_verify_latency_seconds_bucket{{le="+Inf"}} {running}')
            lines.append(f"scicheck_verify_latency_seconds_sum {self._lat_sum:.6f}")
            lines.append(f"scicheck_verify_latency_seconds_count {self._lat_count}")
        return "\n".join(lines) + "\n"


def client_key(headers, peer: Optional[str]) -> str:
    """Identify the caller for rate limiting.

    X-Forwarded-For is client-controlled, so it is only trusted when the
    operator says the app is behind a proxy that sets it.
    """
    if os.environ.get("SCICHECK_TRUST_PROXY") == "1":
        fwd = headers.get("x-forwarded-for", "")
        if fwd:
            return fwd.split(",")[0].strip()
    return peer or "unknown"


def token_ok(headers) -> bool:
    """Optional bearer-token check; constant-time comparison."""
    expected = os.environ.get("SCICHECK_API_TOKEN", "")
    if not expected:
        return True
    got = headers.get("authorization", "")
    if not got.lower().startswith("bearer "):
        return False
    return hmac.compare_digest(got[7:].strip().encode(), expected.encode())


def default_rate_limiter() -> RateLimiter:
    return RateLimiter(limit=_env_int("SCICHECK_RATE_LIMIT", 30))


def default_budget() -> DailyBudget:
    return DailyBudget(limit=_env_int("SCICHECK_LLM_DAILY_BUDGET", 500))


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "SAMEORIGIN",
    "Referrer-Policy": "no-referrer",
}
