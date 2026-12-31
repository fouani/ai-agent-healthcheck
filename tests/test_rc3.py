"""Regression coverage for independently discovered RC3 defects."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from ai_agent_healthcheck.config import HealthcheckConfig
from ai_agent_healthcheck.connectivity import ConnectivityGate
from ai_agent_healthcheck.orchestrator import run_healthcheck
from ai_agent_healthcheck.providers import NVIDIANAdapter
from ai_agent_healthcheck.benchmarks import BenchmarkSuite, BenchmarkResult
from ai_agent_healthcheck.reports import json_report, write_json_file, csv_report
from ai_agent_healthcheck.result import DiagnosticSummary
from ai_agent_healthcheck.retry import http_date_to_seconds, RetryPolicy, BackoffScheduler
from ai_agent_healthcheck.security import validate_endpoint_structure, redact_value
from tests.conftest import MockServer

def cfg(ep=None, **kw):
    return HealthcheckConfig(nvidia_nim_endpoint=ep, mode=kw.pop("mode", "ONLINE"),
                             enable_gpu=False, max_retries=kw.pop("max_retries", 0), **kw)

class RC3(unittest.TestCase):
    def test_cloud_deny_even_when_configured(self):
        config = cfg("https://example.com/v1", mode="LOCAL")
        with patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("network prohibited")):
            report = run_healthcheck(config)
        self.assertEqual(report.providers[0].overall_status, "skipped")

    def test_direct_transport_denied(self):
        a = NVIDIANAdapter(cfg(mode="OFFLINE"), ConnectivityGate("OFFLINE"))
        with patch.object(a._opener, "open", side_effect=AssertionError("network prohibited")):
            self.assertIsNone(a._fetch_json("https://example.com")[0])
        self.assertEqual(a.http_requests_used, 0)

    def test_private_addresses_only(self):
        for url, permitted in [("http://192.168.1.1", True), ("http://[::1]", True),
                               ("http://8.8.8.8", False), ("http://169.254.169.254", False),
                               ("http://localhost.evil.test", False)]:
            self.assertEqual(ConnectivityGate("LOCAL", frozenset({url})).may_contact(url), permitted)

    def test_prefix_preserved(self):
        with MockServer() as srv:
            srv.set_route("/proxy/v1/models", {"body": {"data": [{"id": "chosen"}]}})
            srv.set_route("/proxy/v1/chat/completions", {"body": {"choices": [{"message": {"content": "OK"}}]}})
            a = NVIDIANAdapter(cfg(srv.base_url+"/proxy/v1"), ConnectivityGate("ONLINE"))
            r = a.run_diagnostics()
            self.assertEqual(r.overall_status, "ok")
            self.assertEqual(r.results[-1].model, "chosen")
            self.assertEqual(json.loads(srv.call_log()[-1]["body"])["model"], "chosen")

    def test_non_json_403_is_auth(self):
        with MockServer() as srv:
            srv.set_route("/v1/models", {"status": 403, "body": "Forbidden"})
            a = NVIDIANAdapter(cfg(srv.base_url), ConnectivityGate("ONLINE"))
            r = a.run_diagnostics()
            self.assertEqual(r.results[0].error_classification, "auth")
            self.assertEqual(len(srv.call_log()), 1)

    def test_redirect_not_followed(self):
        with MockServer() as srv:
            srv.set_route("/v1/models", {"status": 302, "headers": {"Location": srv.base_url+"/trap"}, "body": {}})
            a = NVIDIANAdapter(cfg(srv.base_url), ConnectivityGate("ONLINE"))
            r = a.run_diagnostics()
            self.assertEqual(r.results[0].status, "fail")
            self.assertNotIn("/trap", [x["path"] for x in srv.call_log()])

    def test_long_wait_stops_provider(self):
        with MockServer() as srv:
            srv.set_route("/v1/models", {"status": 429, "headers": {"Retry-After": "180"}, "body": {}})
            a = NVIDIANAdapter(cfg(srv.base_url, max_retries=3), ConnectivityGate("ONLINE"))
            r = a.run_diagnostics()
            self.assertEqual(len(srv.call_log()), 1)
            self.assertEqual(r.results[0].retry_count, 0)
            self.assertEqual(r.results[0].retry_after_seconds, 180)

    def test_distinct_benchmark_prompts_and_validation(self):
        with MockServer() as srv:
            srv.set_route("/v1/chat/completions", {"body": {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}})
            c = cfg(srv.base_url, enable_benchmarks=True)
            a = NVIDIANAdapter(c, ConnectivityGate("ONLINE"))
            results = BenchmarkSuite(c,a).to_dicts()
            prompts = [json.loads(x["body"])["messages"][0]["content"] for x in srv.call_log()]
            self.assertEqual(len(set(prompts)), 5)
            self.assertTrue(results[0]["complete"])
            self.assertFalse(results[2]["complete"])
            self.assertFalse(results[3]["complete"])
            self.assertFalse(results[4]["complete"])

    def test_wait_budget(self):
        with MockServer() as srv:
            srv.set_route("/v1/chat/completions", {"status": 429, "headers": {"Retry-After": "5"}, "body": {}})
            c = cfg(srv.base_url, max_retries=3, enable_benchmarks=True, benchmark_wait_budget_seconds=0)
            a = NVIDIANAdapter(c, ConnectivityGate("ONLINE"))
            with patch("ai_agent_healthcheck.providers.base.time.sleep", side_effect=AssertionError("wait not allowed")):
                BenchmarkSuite(c,a).run_all()
            self.assertEqual(len(srv.call_log()), 1)

    def test_global_budget(self):
        with MockServer() as srv:
            srv.set_route("/v1/models", {"body": {"data": [{"id": "chosen"}]}})
            srv.set_route("/v1/chat/completions", {"body": {"choices": [{"message": {"content": "OK"}}]}})
            c = cfg(srv.base_url, openai_compat_endpoint=srv.base_url,
                    enable_benchmarks=True, benchmark_request_budget=1)
            run_healthcheck(c)
            self.assertEqual(len(srv.call_log()), 5)

    def test_endpoint_validation(self):
        for bad in ("https://host:99999", "https://host?token=value", "https://host#fragment",
                    "http://user:SECRET@host", "https://host\n"):
            with self.assertRaises(ValueError) as e:
                validate_endpoint_structure(bad)
            self.assertNotIn("SECRET", str(e.exception))

    def test_redact_reports_and_preserve_types(self):
        key = 'fake"fixture-key'
        with MockServer() as srv:
            srv.set_route("/v1/models", {"body": {"data": [{"id": key}]}})
            srv.set_route("/v1/chat/completions", {"body": {"choices": [{"message": {"content": key}}]}})
            c = cfg(srv.base_url, nvidia_nim_api_key=key)
            s = run_healthcheck(c)
            self.assertNotIn(key, csv_report(s,c))
            self.assertNotIn(key.replace('"','\\"'), json_report(s,c))
            with tempfile.TemporaryDirectory() as d:
                target = Path(d)/"report.json"
                write_json_file(s,c,str(target))
                json.loads(target.read_text())
        self.assertEqual(redact_value([1, True, None, key], {"k":key}), [1, True, None, "[REDACTED]"])

    def test_benchmark_dataclass_json_serializable(self):
        s = DiagnosticSummary()
        s.benchmarks.append(BenchmarkResult("x","x",None,{},None,None,False))
        self.assertEqual(json.loads(json_report(s,None))["diagnostic_summary"]["benchmarks"][0]["name"], "x")

    def test_retry_number_validation(self):
        for invalid in ("nan","inf","-1"):
            self.assertIsNone(http_date_to_seconds(invalid))
        s = BackoffScheduler(RetryPolicy(max_backoff_seconds=1))
        for _ in range(3):
            self.assertLessEqual(s.next_delay(429,None),1)
