"""Tests for bounded exponential backoff with jitter."""

import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.retry import BackoffScheduler, RetryPolicy


class TestBackoffScheduler(unittest.TestCase):
    def test_no_retry_when_exhausted(self):
        pol = RetryPolicy(max_retries=2, base_backoff_seconds=1.0)
        sched = BackoffScheduler(pol)
        self.assertGreaterEqual(sched.next_delay(429, "rate limited", None), 0)
        self.assertGreaterEqual(sched.next_delay(429, "rate limited", None), 0)
        self.assertEqual(sched.next_delay(429, "rate limited", None), -1.0)

    def test_respects_retry_after(self):
        pol = RetryPolicy(max_retries=3, base_backoff_seconds=1.0)
        sched = BackoffScheduler(pol)
        delay = sched.next_delay(429, "rate limited", retry_after=10.0)
        self.assertEqual(delay, 10.0)
        self.assertEqual(sched.attempts[0].retry_after_seconds, 10.0)

    def test_caps_backoff_at_max(self):
        pol = RetryPolicy(max_retries=5, base_backoff_seconds=1.0, max_backoff_seconds=5.0, jitter=False)
        sched = BackoffScheduler(pol)
        d1 = sched.next_delay(500, "err", None)
        d2 = sched.next_delay(500, "err", None)
        d3 = sched.next_delay(500, "err", None)
        d4 = sched.next_delay(500, "err", None)
        d5 = sched.next_delay(500, "err", None)
        # Exponential: 1, 2, 4 -> capped at 5
        self.assertAlmostEqual(d1, 1.0)
        self.assertAlmostEqual(d2, 2.0)
        self.assertAlmostEqual(d3, 4.0)
        self.assertAlmostEqual(d4, 5.0)
        self.assertAlmostEqual(d5, 5.0)
        self.assertEqual(sched.next_delay(500, "err", None), -1.0)

    def test_jitter_range(self):
        pol = RetryPolicy(max_retries=3, base_backoff_seconds=1.0, jitter=True)
        sched = BackoffScheduler(pol)
        d = sched.next_delay(429, "err", None)
        self.assertGreaterEqual(d, 0.5)
        self.assertLessEqual(d, 1.5)

    def test_should_retry_http_status(self):
        pol = RetryPolicy()
        sched = BackoffScheduler(pol)
        self.assertTrue(sched.should_retry_http_status(429))
        self.assertTrue(sched.should_retry_http_status(503))
        self.assertTrue(sched.should_retry_http_status(None))  # network
        self.assertFalse(sched.should_retry_http_status(401))
        self.assertFalse(sched.should_retry_http_status(404))

    def test_summary_records_attempts(self):
        pol = RetryPolicy(max_retries=1)
        sched = BackoffScheduler(pol)
        sched.next_delay(429, "rl", None)
        sched.record_final(429, "exhausted")
        summary = sched.summary()
        self.assertEqual(len(summary), 2)
        self.assertEqual(summary[1]["error"], "exhausted")


if __name__ == "__main__":
    unittest.main()
