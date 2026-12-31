"""Evaluation-only Groq pacing shared by the agent and RAGAS judge."""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any

from groq import RateLimitError
from langchain_groq import ChatGroq
from pydantic import PrivateAttr

logger = logging.getLogger(__name__)


class QuotaCooldownError(RuntimeError):
    """The server requested a cooldown too long for an automatic in-run retry."""


class RequestPacer:
    """Serialize calls, leave a gap, and honor rate-limit cooldowns before retrying."""

    def __init__(self, interval_seconds=7.0, clock=time.monotonic, sleep=time.sleep):
        self.interval_seconds = interval_seconds
        self.clock = clock
        self.sleep = sleep
        self.lock = threading.Lock()
        self.next_allowed = 0.0

    def call(self, request: Callable[[], Any]) -> Any:
        # Keep the gate through the actual HTTP call so batched async prompts
        # cannot all dispatch together after their callbacks have completed.
        with self.lock:
            for attempt in range(3):
                while (delay := self.next_allowed - self.clock()) > 0:
                    if delay > 120:
                        raise QuotaCooldownError(
                            f"Groq requested a cooldown of about {math.ceil(delay)} seconds. "
                            "Resume after that wait; predictions and score checkpoints are saved."
                        )
                    self.sleep(min(delay, 30.0))
                try:
                    return request()
                except RateLimitError as exc:
                    try:
                        retry_after = float(exc.response.headers.get("retry-after", "60"))
                    except ValueError:
                        retry_after = 60.0
                    if not math.isfinite(retry_after):
                        retry_after = 60.0
                    cooldown = max(60.0, retry_after)
                    self.next_allowed = self.clock() + cooldown
                    if cooldown > 120:
                        raise QuotaCooldownError(
                            f"Groq requested a {math.ceil(cooldown)}-second cooldown. "
                            "Resume after that wait; predictions and score checkpoints are saved."
                        ) from exc
                    if attempt == 2:
                        raise
                    logger.warning("Groq rate limit: cooling down for %.0f seconds.", cooldown)
                finally:
                    self.next_allowed = max(self.next_allowed,
                                            self.clock() + self.interval_seconds)
        raise RuntimeError("Groq request exhausted retries.")


class PacedChatGroq(ChatGroq):
    """Use one shared gate for sync and async evaluation requests."""

    _request_pacer: RequestPacer = PrivateAttr(default_factory=RequestPacer)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        generate = super()._generate
        return self._request_pacer.call(
            lambda: generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        )

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        # Use the same sync transport in a worker so the gate also covers async
        # RAGAS batches, without blocking the asyncio event loop while waiting.
        manager = run_manager.get_sync() if run_manager is not None else None
        return await asyncio.to_thread(
            self._generate, messages, stop=stop, run_manager=manager, **kwargs
        )


def create_groq_client(model: str, api_key: str, pacer: RequestPacer) -> PacedChatGroq:
    # Retries must pass through our shared gate, rather than invisible SDK retries.
    client = PacedChatGroq(model=model, api_key=api_key, temperature=0, n=1, max_retries=0)
    client._request_pacer = pacer
    return client
