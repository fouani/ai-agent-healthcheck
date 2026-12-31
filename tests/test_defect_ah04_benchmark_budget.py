"""Regression tests for AH-04: benchmark budget enforcement at HTTP level.

With benchmark_request_budget=0 no HTTP requests are made. The budget counts
every HTTP attempt, including retries.

All requests go to localhost mocks — no API keys, no internet.
"""

import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.benchmarks import BenchmarkSuite
from ai_agent_healthcheck.config import HealthcheckConfig
from ai_agent_healthcheck.connectivity import ConnectivityGate
from ai_agent_healthcheck.providers import NVIDIANAdapter
from tests.conftest import MockServer


def make_config(**overrides):
    cfg = HealthcheckConfig(
        mode="ONLINE",
        enable_benchmarks=True,
        request_timeout_seconds=5,
        max_retries=1,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


class TestBenchmarkBudget(unittest.TestCase):
    def test_budget_zero_makes_no_http_requests(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route(
                "/v1/models",
                {"status": 200, "body": {"data": [{"id": "nim/healthcheck"}]}},
            )
            srv.set_route(
                "/v1/chat/completions",
                {"status": 200, "body": {"choices": [{"message": {"content": "hi"}}]}},
            )
            cfg = make_config(
                nvidia_nim_endpoint=ep,
                benchmark_request_budget=0,
            )
            adapter = NVIDIANAdapter(cfg, ConnectivityGate(mode="ONLINE"))
            results = BenchmarkSuite(cfg, adapter).to_dicts()
            self.assertEqual(len(results), 5)
            # Every benchmark reports budget exhaustion and none ran.
            for result in results:
                self.assertFalse(result["complete"])
                self.assertEqual(result["error"], "benchmark request budget exhausted")
            self.assertEqual(adapter.http_requests_used, 0)
            self.assertEqual(srv.call_log(), [])

    def test_budget_counts_retries(self):
        with MockServer() as srv:
            srv.set_route("/v1/chat/completions", {"status": 503, "body": {"error": "temporary"}})
            cfg = make_config(nvidia_nim_endpoint=srv.base_url, benchmark_request_budget=3,
                              max_retries=4, base_backoff_seconds=0)
            adapter = NVIDIANAdapter(cfg, ConnectivityGate(mode="ONLINE"))
            results = BenchmarkSuite(cfg, adapter).to_dicts()
            self.assertEqual(adapter.http_requests_used, 3)
            self.assertEqual(len(srv.call_log()), 3)
            self.assertTrue(all(c["path"] == "/v1/chat/completions" for c in srv.call_log()))
            self.assertFalse(results[0]["complete"])
            self.assertEqual(results[1]["error"], "benchmark request budget exhausted")


if __name__ == "__main__":
    unittest.main()
