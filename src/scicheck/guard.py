"""Two limits that protect a public demo: requests per visitor, model calls per day.

Both live in the memory of one process. With several copies of the service each
copy counts on its own, so these are soft limits; the hard limit is the prepaid
balance of the model key. A shared store would be the next step with more traffic.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Callable, Deque, Dict


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "")
    if value and not value.isdigit():
        raise ValueError(f"{name} must be a whole number, not {value!r}")
    return int(value or default)


class RateLimiter:
    """At most `limit` requests per `window` seconds for each visitor. limit 0 = off."""

    def __init__(self, limit: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self.limit, self.window, self._clock = limit, window, clock
        self._hits: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, visitor: str) -> bool:
        if self.limit <= 0:
            return True
        now = self._clock()
        with self._lock:
            if len(self._hits) > 1000:       # forget visitors whose last request is too old to matter
                self._hits = {v: q for v, q in self._hits.items() if now - q[-1] < self.window}
            hits = self._hits.setdefault(visitor, deque())
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


class DailyBudget:
    """At most `limit` model calls per UTC day. limit 0 = no limit."""

    def __init__(self, limit: int, clock: Callable[[], float] = time.time):
        self.limit, self._clock = limit, clock
        self._day, self.used = 0, 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        """Reserve one call before it is made, so parallel requests can never go over the limit."""
        with self._lock:
            today = int(self._clock() // 86400)
            if today != self._day:
                self._day, self.used = today, 0
            if self.limit and self.used >= self.limit:
                return False
            self.used += 1
            return True
