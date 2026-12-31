"""Test pacing and rate-limit recovery without actual waits or external APIs."""

from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from groq import RateLimitError

from eval.groq_client import QuotaCooldownError, RequestPacer


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, delay):
        self.now += delay


def rate_limit(retry_after="6"):
    return RateLimitError("rate limited", response=httpx.Response(
        429, request=httpx.Request("POST", "https://api.groq.com/test"),
        headers={"retry-after": retry_after}), body=None)


def test_concurrent_requests_share_one_pacing_gate():
    clock = Clock()
    pacer = RequestPacer(7, clock, clock.sleep)
    starts = []

    def request():
        starts.append(clock())
        return "response"

    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(lambda _: pacer.call(request), range(12)))
    assert results == ["response"] * 12
    assert starts == [7 * index for index in range(12)]
    assert all(sum(start <= t < start + 60 for t in starts) <= 9 for start in starts)


def test_rate_limit_cools_down_then_retries_actual_request():
    clock = Clock()
    pacer = RequestPacer(7, clock, clock.sleep)
    starts = []

    def request():
        starts.append(clock())
        if len(starts) == 1:
            raise rate_limit()
        return "response"

    assert pacer.call(request) == "response"
    assert starts == [0, 60]
    assert pacer.call(lambda: clock()) == 67


def test_persistent_rate_limit_fails_after_bounded_retries():
    clock = Clock()
    pacer = RequestPacer(7, clock, clock.sleep)
    starts = []

    def request():
        starts.append(clock())
        raise rate_limit()

    with pytest.raises(RateLimitError):
        pacer.call(request)
    assert starts == [0, 60, 120]


def test_long_quota_cooldown_stops_without_sleeping_or_repeating_requests():
    clock = Clock()
    pacer = RequestPacer(7, clock, clock.sleep)
    starts = []

    def request():
        starts.append(clock())
        raise rate_limit("864")

    with pytest.raises(QuotaCooldownError, match="864"):
        pacer.call(request)
    with pytest.raises(QuotaCooldownError, match="864"):
        pacer.call(request)
    assert starts == [0]
    assert clock() == 0
