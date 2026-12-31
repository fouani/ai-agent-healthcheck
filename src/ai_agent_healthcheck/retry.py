"""AI Agent Healthcheck — bounded exponential backoff with jitter.

Respects Retry-After headers (numeric seconds or HTTP-date). Never retries
indefinitely.
"""

from __future__ import annotations

import email.utils
import random
import time
import math
from datetime import timezone
from dataclasses import dataclass
from typing import Optional


@dataclass
class RetryPolicy:
    max_retries: int = 3
    base_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 30.0
    jitter: bool = True


@dataclass
class AttemptRecord:
    attempt: int
    http_status: Optional[int]
    error: Optional[str]
    waited_seconds: float
    retry_after_seconds: Optional[float] = None


class BackoffScheduler:
    """Computes bounded backoff delays with optional jitter."""

    def __init__(self, policy: RetryPolicy) -> None:
        self.policy = policy
        self.attempts: list[AttemptRecord] = []

    def reset(self) -> None:
        """Clear retry accounting for a new HTTP request.

        Each HTTP request (_fetch_json call) starts with a clean retry ledger
        so backoff delays and attempt counts are computed per-request rather
        than accumulating across unrelated requests.
        """
        self.attempts = []

    def next_delay(self, http_status: Optional[int], error: Optional[str], retry_after: Optional[float] = None) -> float:
        """Return seconds to wait before the next attempt, or -1 if no more retries.

        If a Retry-After value is provided and it exceeds max_backoff_seconds,
        retrying is stopped (-1) and the caller should report the required
        waiting period instead of retrying.
        """
        attempt_index = len(self.attempts)  # 0-based; next attempt is attempt_index + 1
        if attempt_index >= self.policy.max_retries:
            return -1.0

        # Respect a valid Retry-After value first.
        if retry_after is not None and retry_after >= 0:
            if retry_after > self.policy.max_backoff_seconds:
                # Server asked us to wait longer than we are willing to back off.
                # Stop retrying and report the required waiting period.
                self.attempts.append(
                    AttemptRecord(
                        attempt=attempt_index + 1,
                        http_status=http_status,
                        error=error,
                        waited_seconds=0.0,
                        retry_after_seconds=retry_after,
                    )
                )
                return -1.0
            delay = retry_after
        else:
            delay = min(self.policy.base_backoff_seconds * (2 ** attempt_index), self.policy.max_backoff_seconds)
            if self.policy.jitter:
                delay = min(self.policy.max_backoff_seconds, delay * (0.5 + random.random()))  # 0.5x to 1.5x

        self.attempts.append(
            AttemptRecord(
                attempt=attempt_index + 1,
                http_status=http_status,
                error=error,
                waited_seconds=delay,
                retry_after_seconds=retry_after,
            )
        )
        return delay

    def record_final(self, http_status: Optional[int], error: Optional[str]) -> None:
        """Record the final (failed) attempt without scheduling another."""
        self.attempts.append(
            AttemptRecord(
                attempt=len(self.attempts) + 1,
                http_status=http_status,
                error=error,
                waited_seconds=0.0,
            )
        )

    def should_retry_http_status(self, http_status: Optional[int]) -> bool:
        """True if this HTTP status warrants a retry (per conservative policy)."""
        if http_status is None:
            return True  # network-level failures are retried
        return http_status in (429, 500, 502, 503, 504)

    def summary(self) -> list[dict]:
        return [
            {
                "attempt": a.attempt,
                "http_status": a.http_status,
                "error": a.error,
                "waited_seconds": a.waited_seconds,
                "retry_after_seconds": a.retry_after_seconds,
            }
            for a in self.attempts
        ]


def http_date_to_seconds(retry_after: str) -> Optional[float]:
    """Parse a Retry-After value that may be an HTTP-date or delta-seconds.

    Returns seconds (float) until the requested retry time, or None if the
    value cannot be parsed. Never returns a value in the past (clamps to 0).
    """
    if not retry_after:
        return None
    # Numeric delta-seconds first.
    try:
        value = float(retry_after)
        return value if math.isfinite(value) and value >= 0 else None
    except (TypeError, ValueError):
        pass
    # HTTP-date format: parse and convert to seconds from now.
    try:
        retry_dt = email.utils.parsedate_to_datetime(retry_after)
    except (TypeError, ValueError, IndexError):
        return None
    if retry_dt is None:
        return None
    now = email.utils.formatdate(time.time(), usegmt=True)
    now_dt = email.utils.parsedate_to_datetime(now)
    if now_dt is None:
        return None
    if retry_dt.tzinfo is None:
        retry_dt = retry_dt.replace(tzinfo=timezone.utc)
    delta = (retry_dt - now_dt).total_seconds()
    return max(delta, 0.0)


def sleep_interruptible(seconds: float) -> None:
    """Sleep for the given duration (bounded, test-friendly wrapper around time.sleep)."""
    if seconds <= 0:
        return
    time.sleep(min(seconds, 60.0))
