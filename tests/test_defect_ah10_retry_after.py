"""Regression tests for AH-10: numeric and HTTP-date Retry-After.

HTTP-date Retry-After values are parsed into seconds. When the requested wait
exceeds max_backoff_seconds, retry stops and the required waiting period is
reported instead of retrying.

All requests go to localhost mocks — no API keys, no internet.
"""

import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.config import HealthcheckConfig
from ai_agent_healthcheck.connectivity import ConnectivityGate
from ai_agent_healthcheck.providers import NVIDIANAdapter
from ai_agent_healthcheck.retry import BackoffScheduler, RetryPolicy, http_date_to_seconds
from tests.conftest import MockServer


def make_config(**overrides):
    cfg = HealthcheckConfig(
        mode="LOCAL",
        request_timeout_seconds=5,
        max_retries=1,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def local_gate(ep):
    return ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({ep}))


class TestRetryAfter(unittest.TestCase):
    def test_numeric_retry_after_parsed(self):
        self.assertEqual(http_date_to_seconds("5"), 5.0)
        self.assertEqual(http_date_to_seconds("0"), 0.0)
        self.assertEqual(http_date_to_seconds("2.5"), 2.5)
        self.assertIsNone(http_date_to_seconds("not-a-number"))
        self.assertIsNone(http_date_to_seconds(""))

    def test_http_date_retry_after_parsed(self):
        # A date in the past clamps to 0 (never negative).
        past = "Wed, 21 Oct 2015 07:28:00 GMT"
        self.assertEqual(http_date_to_seconds(past), 0.0)
        # A date far in the future resolves to a large positive delta.
        future = "Wed, 21 Oct 2099 07:28:00 GMT"
        delta = http_date_to_seconds(future)
        self.assertGreater(delta, 0)

    def test_adapter_reports_numeric_retry_after(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route(
                "/v1/models",
                {
                    "status": 429,
                    "headers": {"Retry-After": "3"},
                    "body": {"error": "rate limited"},
                },
            )
            cfg = make_config(nvidia_nim_endpoint=ep)
            cfg.max_retries = 0
            adapter = NVIDIANAdapter(cfg, local_gate(ep))
            report = adapter.run_diagnostics()
            inventory = [r for r in report.results if r.check_name == "model_inventory"][0]
            self.assertEqual(inventory.status, "warn")
            self.assertEqual(inventory.retry_after_seconds, 3.0)
            self.assertEqual(inventory.error_classification, "rate_limit")

    def test_retry_after_exceeding_max_backoff_stops_retry_and_reports_wait(self):
        policy = RetryPolicy(max_retries=3, base_backoff_seconds=1.0, max_backoff_seconds=5.0)
        scheduler = BackoffScheduler(policy)
        delay = scheduler.next_delay(429, "rate limited", retry_after=120.0)
        self.assertEqual(delay, -1.0)
        self.assertEqual(scheduler.attempts[0].retry_after_seconds, 120.0)

    def test_adapter_stops_retrying_when_http_date_retry_after_exceeds_max_backoff(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route(
                "/v1/models",
                {
                    "status": 429,
                    "headers": {"Retry-After": "Wed, 21 Oct 2099 07:28:00 GMT"},
                    "body": {"error": "rate limited"},
                },
            )
            cfg = make_config(nvidia_nim_endpoint=ep)
            cfg.max_retries = 3
            cfg.max_backoff_seconds = 5.0
            adapter = NVIDIANAdapter(cfg, local_gate(ep))
            report = adapter.run_diagnostics()
            inventory = [r for r in report.results if r.check_name == "model_inventory"][0]
            # Retried zero times: one call to /v1/models, then stop and
            # report the wait; the unrelated /v1/chat/completions 404 is
            # part of the completion check, not a retry.
            model_calls = [c for c in srv.call_log() if c["path"] == "/v1/models"]
            self.assertEqual(len(model_calls), 1)
            self.assertEqual(inventory.status, "warn")
            self.assertGreater(inventory.retry_after_seconds, 0)
            self.assertEqual(inventory.error_classification, "rate_limit")


if __name__ == "__main__":
    unittest.main()
