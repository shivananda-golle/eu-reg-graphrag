"""
Rate limiting for the public demo.

The binding constraint is the Groq free tier behind every live answer: the
generator allows ~8K tokens/minute and a daily token budget, and one answer costs
~2.5K tokens. So a per-IP limit alone isn't enough — a handful of honest visitors
could still exhaust the shared quota. Three layers:

  global per minute  -> stay under the provider's tokens-per-minute wall
  global per day     -> never burn the whole daily quota
  per IP             -> no single visitor (or script) hogs the budget

State is in-process memory (reset on restart) — right for a single-container demo.
Cached sample answers cost nothing and are never limited.
"""

import os
import threading
import time
from collections import defaultdict, deque

MINUTE, TEN_MIN, DAY = 60, 600, 86_400


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


class RateLimiter:
    def __init__(self, global_per_min: int, global_per_day: int,
                 ip_per_10min: int, ip_per_day: int, clock=time.time):
        self.limits = {
            "global_min": (global_per_min, MINUTE),
            "global_day": (global_per_day, DAY),
            "ip_10min": (ip_per_10min, TEN_MIN),
            "ip_day": (ip_per_day, DAY),
        }
        self.clock = clock
        self._global: deque[float] = deque()
        self._by_ip: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> "RateLimiter":
        return cls(
            global_per_min=_env_int("RATE_GLOBAL_PER_MIN", 3),
            global_per_day=_env_int("RATE_GLOBAL_PER_DAY", 60),
            ip_per_10min=_env_int("RATE_IP_PER_10MIN", 5),
            ip_per_day=_env_int("RATE_IP_PER_DAY", 20),
        )

    @staticmethod
    def _count_and_wait(events: deque, limit: int, window: int, now: float) -> tuple[int, float]:
        """Events inside the window, and seconds until the oldest one expires."""
        recent = [t for t in events if t > now - window]
        wait = (recent[0] + window - now) if len(recent) >= limit else 0.0
        return len(recent), wait

    def check(self, ip: str) -> str | None:
        """Record a live question and return None if allowed; otherwise return a
        visitor-facing message (nothing is recorded for a refused question)."""
        with self._lock:
            now = self.clock()
            ip_events = self._by_ip[ip]
            # drop events older than the longest window
            for q in (self._global, ip_events):
                while q and q[0] <= now - DAY:
                    q.popleft()

            checks = [
                ("ip_day", ip_events, "You've reached today's question limit for this demo. "
                                      "Try the sample questions — they're instant and unlimited."),
                ("ip_10min", ip_events, "You're asking quickly — please wait {wait} before your next question."),
                ("global_day", self._global, "The demo has used today's free LLM budget. Sample "
                                             "questions still work; live questions reset within {wait}."),
                ("global_min", self._global, "The demo is busy right now — please try again in {wait}."),
            ]
            for name, events, message in checks:
                limit, window = self.limits[name]
                count, wait = self._count_and_wait(events, limit, window, now)
                if count >= limit:
                    return message.format(wait=_human(wait))

            self._global.append(now)
            ip_events.append(now)
            return None


def _human(seconds: float) -> str:
    seconds = max(1, int(seconds + 0.999))
    if seconds < 90:
        return f"{seconds} seconds"
    if seconds < 5400:
        return f"{round(seconds / 60)} minutes"
    return f"{round(seconds / 3600)} hours"


def client_ip(headers, fallback: str | None = None) -> str:
    """Visitor IP. Behind the Hugging Face proxy the socket peer is the proxy, so
    use the first X-Forwarded-For hop when present."""
    forwarded = (headers or {}).get("X-Forwarded-For") or (headers or {}).get("x-forwarded-for")
    if isinstance(forwarded, str) and forwarded.strip():
        return forwarded.split(",")[0].strip()
    # Only trust a real string: anything else (None, or a non-string from an unusual
    # runtime) would give every request a different key and silently bypass limits.
    return fallback if isinstance(fallback, str) and fallback else "unknown"
