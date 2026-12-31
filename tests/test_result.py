"""Tests for the shared diagnostic result schema."""

import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.result import DiagnosticResult, ProviderReport, DiagnosticSummary


class TestDiagnosticResult(unittest.TestCase):
    def test_defaults(self):
        r = DiagnosticResult(provider="p", endpoint="e", check_name="c", status="ok")
        self.assertEqual(r.provider, "p")
        self.assertEqual(r.status, "ok")
        self.assertIsNone(r.http_status)
        self.assertIsNone(r.latency_ms)
        self.assertEqual(r.retry_count, 0)
        self.assertEqual(r.message, "")
        self.assertEqual(r.details, {})

    def test_to_dict_from_dict_roundtrip(self):
        r = DiagnosticResult(
            provider="NVIDIA NIM",
            endpoint="https://example.com",
            check_name="model_inventory",
            status="ok",
            http_status=200,
            latency_ms=123.4,
            model="nim/healthcheck",
            message="ok",
            details={"observed": True},
            retry_count=1,
            retry_after_seconds=5.0,
            error_classification=None,
        )
        d = r.to_dict()
        r2 = DiagnosticResult.from_dict(d)
        self.assertEqual(r2.provider, r.provider)
        self.assertEqual(r2.http_status, r.http_status)
        self.assertEqual(r2.retry_after_seconds, r.retry_after_seconds)

    def test_provider_report_overall_status(self):
        pr = ProviderReport(provider="x", endpoint="y")
        self.assertEqual(pr.overall_status, "skipped")
        pr.add(DiagnosticResult(provider="x", endpoint="y", check_name="a", status="ok"))
        pr.add(DiagnosticResult(provider="x", endpoint="y", check_name="b", status="fail"))
        self.assertEqual(pr.overall_status, "fail")

    def test_diagnostic_summary_overall(self):
        s = DiagnosticSummary()
        self.assertEqual(s.overall_status, "skipped")
        pr = ProviderReport(provider="x", endpoint="y")
        pr.add(DiagnosticResult(provider="x", endpoint="y", check_name="a", status="ok"))
        s.add_provider(pr)
        self.assertEqual(s.overall_status, "ok")


if __name__ == "__main__":
    unittest.main()
