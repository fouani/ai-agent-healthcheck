"""Regression tests for AH-05: BenchmarkResult serialization.

BenchmarkResult.to_dict() must serialize through json.dumps without TypeError,
and json_report must serialize benchmarks without TypeError. console_report
must not raise AttributeError when benchmarks are present.

No HTTP, no API keys.
"""

import json
import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.benchmarks import BenchmarkResult
from ai_agent_healthcheck.reports import console_report, json_report
from ai_agent_healthcheck.result import DiagnosticSummary
from ai_agent_healthcheck.config import HealthcheckConfig


def make_result(**overrides):
    data = dict(
        name="response_latency",
        provider="NVIDIA NIM",
        model="nim/healthcheck",
        config={"endpoint": "https://example.com/v1"},
        latency_ms=12.5,
        tokens_per_second=42.0,
        complete=True,
        error=None,
        observed=True,
        details={"checks_covered": ["model_inventory"]},
    )
    data.update(overrides)
    return BenchmarkResult(**data)


class TestBenchmarkSerialization(unittest.TestCase):
    def test_to_dict_serializes_via_json_without_typeerror(self):
        result = make_result()
        payload = json.dumps(result.to_dict())
        self.assertIn("response_latency", payload)
        self.assertIn("nim/healthcheck", payload)

    def test_json_report_serializes_benchmarks_without_typeerror(self):
        summary = DiagnosticSummary(mode="ONLINE")
        summary.benchmarks = [make_result().to_dict(), make_result(name="simple_text_generation").to_dict()]
        out = json_report(summary, HealthcheckConfig(mode="ONLINE"))
        data = json.loads(out)
        self.assertEqual(len(data["diagnostic_summary"]["benchmarks"]), 2)
        self.assertEqual(data["diagnostic_summary"]["benchmarks"][0]["name"], "response_latency")

    def test_console_report_with_benchmark_objects_does_not_raise(self):
        summary = DiagnosticSummary(mode="ONLINE")
        summary.benchmarks = [make_result(), make_result(name="structured_json_output", complete=False)]
        out = console_report(summary, HealthcheckConfig(mode="ONLINE"))
        self.assertIn("response_latency: ok", out)
        self.assertIn("structured_json_output: fail", out)

    def test_json_report_without_benchmarks(self):
        summary = DiagnosticSummary(mode="OFFLINE")
        out = json_report(summary, HealthcheckConfig(mode="OFFLINE"))
        data = json.loads(out)
        self.assertEqual(data["diagnostic_summary"]["benchmarks"], [])


if __name__ == "__main__":
    unittest.main()
