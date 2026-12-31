"""Final review edge cases; all network use is local fixtures or mocks."""
import http.client
import json
import unittest
from unittest.mock import patch
from ai_agent_healthcheck.config import HealthcheckConfig
from ai_agent_healthcheck.connectivity import ConnectivityGate
from ai_agent_healthcheck.providers import NVIDIANAdapter
from ai_agent_healthcheck.orchestrator import run_healthcheck
from ai_agent_healthcheck.reports import console_report
from ai_agent_healthcheck.result import DiagnosticSummary, ProviderReport, DiagnosticResult
from tests.conftest import MockServer

class RC4(unittest.TestCase):
    def adapter(self, endpoint, **kw):
        return NVIDIANAdapter(HealthcheckConfig(mode="ONLINE", nvidia_nim_endpoint=endpoint,
                                                enable_gpu=False, max_retries=0, **kw),
                              ConnectivityGate("ONLINE"))

    def test_incomplete_http_response_classified(self):
        adapter = self.adapter("http://127.0.0.1:1")
        with patch.object(adapter._opener, "open", side_effect=http.client.IncompleteRead(b"partial")):
            status, body, error, _, _ = adapter._fetch_json("http://127.0.0.1:1/v1/models")
        self.assertIsNone(status)
        self.assertIsNone(body)
        self.assertEqual(error, "network error: connection")
        self.assertEqual(len(adapter.scheduler.attempts), 1)

    def test_nonfinite_json_rejected(self):
        with MockServer() as srv:
            srv.set_route("/nan", {"body": '{"value": NaN}'})
            status, body, error, _, _ = self.adapter(srv.base_url)._fetch_json(srv.base_url + "/nan")
            self.assertEqual(status, 200)
            self.assertIsNone(body)
            self.assertIn("malformed JSON", error)

    def test_deep_json_rejected(self):
        with MockServer() as srv:
            srv.set_route("/deep", {"body": '{"x":' + "[" * 2000 + "0" + "]" * 2000 + "}"})
            status, body, error, _, _ = self.adapter(srv.base_url)._fetch_json(srv.base_url + "/deep")
            self.assertEqual(status, 200)
            self.assertIsNone(body)
            self.assertIn("malformed JSON", error)

    def test_secret_model_never_sent(self):
        secret = "synthetic-credential-example"
        with MockServer() as srv:
            srv.set_route("/v1/models", {"body": {"data": [{"id": secret}]}})
            adapter = self.adapter(srv.base_url, nvidia_nim_api_key=secret)
            report = adapter.run_diagnostics()
            self.assertEqual(len(srv.call_log()), 1)
            self.assertEqual(report.results[-1].status, "fail")
            self.assertNotIn(secret, json.dumps(report.to_dict()))

    def test_secret_prompt_rejected(self):
        config = HealthcheckConfig(synthetic_prompt="api_key=fixture-example-credential")
        with self.assertRaises(ValueError):
            config.validate()

    def test_terminal_escape_and_newline_neutralized(self):
        summary = DiagnosticSummary()
        provider = ProviderReport("name\x1b[31m", "")
        provider.add(DiagnosticResult("name", "", "test", "ok",
                                      message="untrusted\nFAKE STATUS\x1b[2J"))
        summary.add_provider(provider)
        report = console_report(summary, None)
        self.assertNotIn("\x1b", report)
        self.assertNotIn("\nFAKE STATUS", report)
        self.assertIn("\\u001b", report)

    def test_mock_servers_are_isolated(self):
        with MockServer() as first, MockServer() as second:
            first.set_route("/same", {"body": {"which": 1}})
            second.set_route("/same", {"body": {"which": 2}})
            self.assertEqual(self.adapter(first.base_url)._fetch_json(first.base_url+"/same")[1], {"which": 1})
            self.assertEqual(self.adapter(second.base_url)._fetch_json(second.base_url+"/same")[1], {"which": 2})
            self.assertEqual(len(first.call_log()), 1)
            self.assertEqual(len(second.call_log()), 1)

    def test_health_only_provider_not_benchmarked(self):
        with MockServer() as server:
            server.set_route("/health", {"body": {"status":"ok"}})
            summary = run_healthcheck(HealthcheckConfig(mode="ONLINE", hermes_endpoint=server.base_url,
                                                         enable_gpu=False, enable_benchmarks=True))
            self.assertEqual(summary.benchmarks, [])
            self.assertEqual(len(server.call_log()), 1)
