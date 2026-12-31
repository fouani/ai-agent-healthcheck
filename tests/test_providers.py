"""Tests for provider adapters using a disposable mock HTTP server.

All tests run offline against localhost mocks — no API keys, no internet,
no live models, no GPUs required.
"""

import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.config import HealthcheckConfig
from ai_agent_healthcheck.connectivity import ConnectivityGate
from ai_agent_healthcheck.providers import (
    LlamaCppAdapter,
    NVIDIANAdapter,
    OllamaAdapter,
    OpenAICompatibleAdapter,
)
from tests.conftest import MockServer


def make_config(mode="LOCAL"):
    return HealthcheckConfig.from_env() if False else HealthcheckConfig(
        mode=mode,
        request_timeout_seconds=5,
        max_retries=1,
    )


class ProviderTestBase(unittest.TestCase):
    def make_gate(self, mode="LOCAL"):
        return ConnectivityGate(mode=mode)


class TestNVIDIANAdapter(ProviderTestBase):
    def test_successful_models_and_completion(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {
                "status": 200,
                "body": {"data": [{"id": "nim/healthcheck"}, {"id": "nim/other"}]},
            })
            srv.set_route("/v1/chat/completions", {
                "status": 200,
                "body": {"choices": [{"message": {"content": "hi"}}]},
            })
            cfg = make_config()
            cfg.nvidia_nim_endpoint = ep
            gate = ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({ep}))
            adapter = NVIDIANAdapter(cfg, gate)
            report = adapter.run_diagnostics()
            self.assertEqual(report.overall_status, "ok")
            inv = [r for r in report.results if r.check_name == "model_inventory"][0]
            self.assertEqual(inv.status, "ok")
            self.assertEqual(inv.http_status, 200)
            comp = [r for r in report.results if r.check_name == "completion"][0]
            self.assertEqual(comp.status, "ok")

    def test_invalid_credentials_401(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {"status": 401, "body": {"error": "bad key"}})
            cfg = make_config()
            cfg.nvidia_nim_endpoint = ep
            gate = ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({ep}))
            adapter = NVIDIANAdapter(cfg, gate)
            report = adapter.run_diagnostics()
            inv = [r for r in report.results if r.check_name == "model_inventory"][0]
            self.assertEqual(inv.status, "fail")
            self.assertEqual(inv.error_classification, "auth")

    def test_missing_endpoint_skipped(self):
        cfg = make_config()
        adapter = NVIDIANAdapter(cfg, self.make_gate())
        report = adapter.run_diagnostics()
        self.assertEqual(report.overall_status, "skipped")
        self.assertEqual(report.results[0].status, "skipped")

    def test_offline_mode_blocked(self):
        with MockServer() as srv:
            cfg = make_config()
            cfg.nvidia_nim_endpoint = srv.base_url
            adapter = NVIDIANAdapter(cfg, self.make_gate("OFFLINE"))
            report = adapter.run_diagnostics()
            self.assertEqual(report.results[0].status, "skipped")

    def test_http429_handling(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {
                "status": 429,
                "headers": {"Retry-After": "3"},
                "body": {"error": "rate limited"},
            })
            cfg = make_config()
            cfg.nvidia_nim_endpoint = ep
            cfg.max_retries = 0
            gate = ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({ep}))
            adapter = NVIDIANAdapter(cfg, gate)
            report = adapter.run_diagnostics()
            inv = [r for r in report.results if r.check_name == "model_inventory"][0]
            self.assertEqual(inv.status, "warn")
            self.assertEqual(inv.error_classification, "rate_limit")
            self.assertEqual(inv.retry_after_seconds, 3.0)


def _gate_local(endpoint):
    return ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({endpoint}))


# Rebind ConnectivityGate for local-mode tests
from ai_agent_healthcheck.connectivity import ConnectivityGate  # noqa: E402


class TestOpenAICompatibleAdapter(ProviderTestBase):
    def test_successful_response(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {"status": 200, "body": {"data": [{"id": "gpt-4o"}]}})
            srv.set_route("/v1/chat/completions", {
                "status": 200,
                "body": {"choices": [{"message": {"content": "ok"}}]},
            })
            cfg = make_config()
            cfg.openai_compat_endpoint = ep
            adapter = OpenAICompatibleAdapter(cfg, _gate_local(ep))
            report = adapter.run_diagnostics()
            self.assertEqual(report.overall_status, "ok")

    def test_unavailable_model_404(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {"status": 200, "body": {"data": []}})
            srv.set_route("/v1/chat/completions", {"status": 404, "body": {"error": "model not found"}})
            cfg = make_config()
            cfg.openai_compat_endpoint = ep
            adapter = OpenAICompatibleAdapter(cfg, _gate_local(ep))
            report = adapter.run_diagnostics()
            comp = [r for r in report.results if r.check_name == "completion"][0]
            self.assertEqual(comp.status, "fail")
            self.assertEqual(comp.error_classification, "client")


class TestLlamaCppAdapter(ProviderTestBase):
    def test_health_models_completion(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/health", {"status": 200, "body": {"status": "ok"}})
            srv.set_route("/v1/models", {"status": 200, "body": {"data": [{"id": "llama-3"}]}})
            srv.set_route("/v1/completions", {"status": 200, "body": {"content": "hi"}})
            cfg = make_config()
            cfg.llamacpp_endpoint = ep
            adapter = LlamaCppAdapter(cfg, _gate_local(ep))
            report = adapter.run_diagnostics()
            self.assertEqual(report.overall_status, "ok")


class TestOllamaAdapter(ProviderTestBase):
    def test_tags_and_generate(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/api/tags", {"status": 200, "body": {"models": [{"name": "llama3"}]}})
            srv.set_route("/api/generate", {"status": 200, "body": {"response": "hi"}})
            cfg = make_config()
            cfg.ollama_endpoint = ep
            adapter = OllamaAdapter(cfg, _gate_local(ep))
            report = adapter.run_diagnostics()
            self.assertEqual(report.overall_status, "ok")


class TestProviderNetworkFailure(unittest.TestCase):
    def test_connection_refused_is_network_error(self):
        with MockServer() as srv:
            ep = "http://127.0.0.1:1"  # nothing listening
            cfg = make_config()
            cfg.nvidia_nim_endpoint = ep
            adapter = NVIDIANAdapter(cfg, _gate_local(ep))
            report = adapter.run_diagnostics()
            inv = [r for r in report.results if r.check_name == "model_inventory"][0]
            self.assertEqual(inv.status, "error")
            self.assertEqual(inv.error_classification, "network")


class TestProviderMissingCredentials(unittest.TestCase):
    def test_no_api_key_rejected_as_auth_failure(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {"status": 401, "body": {"error": "missing credentials"}})
            cfg = make_config()
            # Deliberately no API key set.
            cfg.nvidia_nim_endpoint = ep
            gate = ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({ep}))
            adapter = NVIDIANAdapter(cfg, gate)
            report = adapter.run_diagnostics()
            inv = [r for r in report.results if r.check_name == "model_inventory"][0]
            self.assertEqual(inv.status, "fail")
            self.assertEqual(inv.error_classification, "auth")

    def test_http403_rejected_as_auth_failure(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {"status": 403, "body": {"error": "forbidden"}})
            cfg = make_config()
            cfg.nvidia_nim_endpoint = ep
            gate = ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({ep}))
            adapter = NVIDIANAdapter(cfg, gate)
            report = adapter.run_diagnostics()
            inv = [r for r in report.results if r.check_name == "model_inventory"][0]
            self.assertEqual(inv.status, "fail")
            self.assertEqual(inv.error_classification, "auth")


class TestProviderNetworkTimeout(unittest.TestCase):
    def test_timeout_is_network_error(self):
        with MockServer() as srv:
            ep = srv.base_url
            # Route delays longer than the 5s request timeout.
            srv.set_route("/v1/models", {"status": 200, "body": {"data": []}, "delay": 10})
            cfg = make_config()
            cfg.request_timeout_seconds = 2.0
            cfg.nvidia_nim_endpoint = ep
            gate = ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({ep}))
            adapter = NVIDIANAdapter(cfg, gate)
            report = adapter.run_diagnostics()
            inv = [r for r in report.results if r.check_name == "model_inventory"][0]
            self.assertEqual(inv.status, "error")
            self.assertEqual(inv.error_classification, "network")


class TestProviderMalformedJSON(unittest.TestCase):
    def test_malformed_json_handled_gracefully(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {"status": 200, "body": "not-json-at-all"})
            cfg = make_config()
            cfg.nvidia_nim_endpoint = ep
            gate = ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({ep}))
            adapter = NVIDIANAdapter(cfg, gate)
            report = adapter.run_diagnostics()
            # Should not crash; model inventory reports with zero models.
            inv = [r for r in report.results if r.check_name == "model_inventory"][0]
            self.assertEqual(inv.http_status, 200)


class TestProviderLocalModeBlocksExternal(unittest.TestCase):
    def test_local_mode_blocks_non_allowlisted_endpoint(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {"status": 200, "body": {"data": []}})
            cfg = make_config()
            cfg.nvidia_nim_endpoint = ep
            # Endpoint is configured but NOT in the allowlist -> must be blocked.
            gate = ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset())
            adapter = NVIDIANAdapter(cfg, gate)
            report = adapter.run_diagnostics()
            conn = [r for r in report.results if r.check_name == "connectivity"][0]
            self.assertEqual(conn.status, "skipped")
            self.assertEqual(report.overall_status, "skipped")


class TestProviderRetryExhaustion(unittest.TestCase):
    def test_retry_exhaustion_records_all_attempts(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {
                "status": 429,
                "headers": {"Retry-After": "1"},
                "body": {"error": "rate limited"},
            })
            cfg = make_config()
            cfg.nvidia_nim_endpoint = ep
            cfg.max_retries = 2
            gate = ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({ep}))
            adapter = NVIDIANAdapter(cfg, gate)
            report = adapter.run_diagnostics()
            inv = [r for r in report.results if r.check_name == "model_inventory"][0]
            self.assertEqual(inv.status, "warn")
            self.assertEqual(inv.error_classification, "rate_limit")
            # After max_retries=2, next_delay returns -1.0 (exhausted).
            self.assertEqual(inv.retry_count, 2)
            self.assertEqual(len(inv.details["attempts"]), 3)
            self.assertEqual(len(srv.call_log()), 3)


if __name__ == "__main__":
    unittest.main()
