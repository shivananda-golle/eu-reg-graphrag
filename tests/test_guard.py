"""Demo rate limiter: per-IP and global windows, driven by a fake clock."""

from src.app.guard import RateLimiter, client_ip


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


def limiter(clock, **overrides):
    limits = dict(global_per_min=3, global_per_day=60, ip_per_10min=5, ip_per_day=20)
    return RateLimiter(**{**limits, **overrides}, clock=clock)


def test_global_per_minute_wall_and_recovery():
    clock = Clock()
    rl = limiter(clock)
    assert [rl.check(f"10.0.0.{i}") for i in range(3)] == [None, None, None]
    msg = rl.check("10.0.0.9")
    assert msg and "busy" in msg
    clock.now += 61
    assert rl.check("10.0.0.9") is None


def test_per_ip_window_does_not_block_other_visitors():
    clock = Clock()
    rl = limiter(clock, global_per_min=100)
    for _ in range(5):
        assert rl.check("1.1.1.1") is None
    assert "wait" in rl.check("1.1.1.1")
    assert rl.check("2.2.2.2") is None
    clock.now += 601
    assert rl.check("1.1.1.1") is None


def test_refused_questions_are_not_counted():
    clock = Clock()
    rl = limiter(clock, global_per_min=1)
    assert rl.check("a") is None
    for _ in range(10):
        assert rl.check("b") is not None
    clock.now += 61
    assert rl.check("b") is None  # the ten refusals didn't consume budget


def test_global_daily_budget():
    clock = Clock()
    rl = limiter(clock, global_per_min=100, global_per_day=4, ip_per_10min=100)
    for i in range(4):
        assert rl.check(f"ip{i}") is None
    assert "today's free LLM budget" in rl.check("fresh-visitor")
    clock.now += 86_401
    assert rl.check("fresh-visitor") is None


def test_client_ip_prefers_first_forwarded_hop():
    assert client_ip({"X-Forwarded-For": "203.0.113.7, 10.0.0.1"}) == "203.0.113.7"
    assert client_ip({}, fallback="127.0.0.1") == "127.0.0.1"
    assert client_ip(None) == "unknown"
    assert client_ip({}, fallback=object()) == "unknown"  # non-string peer must not bypass limits
