"""Tests for report exports (console, JSON, CSV)."""

import io
import json
import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.result import (
    DiagnosticResult,
    DiagnosticSummary,
    ProviderReport,
)
from ai_agent_healthcheck.reports import (
    console_report,
    csv_report,
    json_report,
)


class TestReports(unittest.TestCase):
    def _summary(self):
        pr = ProviderReport(provider="NVIDIA NIM", endpoint="https://nim.example.com")
        pr.add(DiagnosticResult(
            provider="NVIDIA NIM", endpoint="https://nim.example.com",
            check_name="model_inventory", status="ok",
            http_status=200, latency_ms=50.0, model="m1",
            message="ok", details={"observed": True},
        ))
        pr.add(DiagnosticResult(
            provider="NVIDIA NIM", endpoint="https://nim.example.com",
            check_name="completion", status="warn",
            http_status=429, latency_ms=120.0, model="m1",
            message="rate limited", retry_count=2,
            retry_after_seconds=5.0, error_classification="rate_limit",
        ))
        s = DiagnosticSummary(mode="OFFLINE")
        s.add_provider(pr)
        return s

    def test_console_report_contains_provider_and_status(self):
        s = self._summary()
        out = console_report(s, s)
        self.assertIn("AI Agent Healthcheck", out)
        self.assertIn("NVIDIA NIM", out)
        self.assertIn("model_inventory", out)
        self.assertIn("rate limited", out)

    def test_json_report_structure(self):
        s = self._summary()
        out = json_report(s, s)
        data = json.loads(out)
        self.assertIn("diagnostic_summary", data)
        self.assertIn("configuration", data)
        self.assertEqual(data["diagnostic_summary"]["provider_count"], 1)
        prov = data["diagnostic_summary"]["providers"][0]
        self.assertEqual(prov["provider"], "NVIDIA NIM")
        self.assertEqual(len(prov["results"]), 2)

    def test_json_report_no_credentials(self):
        s = self._summary()
        out = json_report(s, {"nvidia_nim_api_key": "sk-secret1234567890ab"})
        self.assertNotIn("sk-secret", out)

    def test_csv_report_structure(self):
        s = self._summary()
        out = csv_report(s)
        lines = out.strip().splitlines()
        self.assertEqual(len(lines), 3)  # header + 2 results
        self.assertIn("provider", lines[0])
        self.assertIn("NVIDIA NIM", lines[1])
        self.assertIn("429", lines[2])


if __name__ == "__main__":
    unittest.main()
