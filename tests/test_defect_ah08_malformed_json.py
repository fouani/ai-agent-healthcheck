"""Regression tests for AH-08: malformed JSON counts as failure.

A 200 response with a malformed JSON body must be reported as a failure
(error_classification "malformed", http_status 200), not as a success with an
empty inventory.

All requests go to localhost mocks — no API keys, no internet.
"""

import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.config import HealthcheckConfig
from ai_agent_healthcheck.connectivity import ConnectivityGate
from ai_agent_healthcheck.providers import NVIDIANAdapter, OllamaAdapter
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


MALFORMED_BODIES = ["not-json-at-all", "{broken json", "", "{}"]


class TestMalformedJSON(unittest.TestCase):
    def test_nim_models_malformed_json_is_failure(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {"status": 200, "body": "not-json-at-all"})
            srv.set_route(
                "/v1/chat/completions",
                {"status": 200, "body": {"choices": [{"message": {"content": "hi"}}]}},
            )
            cfg = make_config(nvidia_nim_endpoint=ep)
            adapter = NVIDIANAdapter(cfg, local_gate(ep))
            report = adapter.run_diagnostics()
            inventory = [r for r in report.results if r.check_name == "model_inventory"][0]
            self.assertEqual(inventory.status, "fail")
            self.assertEqual(inventory.error_classification, "malformed")
            self.assertEqual(inventory.http_status, 200)
            self.assertEqual(inventory.http_status, 200)

    def test_nim_completion_malformed_json_is_failure(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {"status": 200, "body": {"data": []}})
            srv.set_route("/v1/chat/completions", {"status": 200, "body": "{broken json"})
            cfg = make_config(nvidia_nim_endpoint=ep)
            adapter = NVIDIANAdapter(cfg, local_gate(ep))
            report = adapter.run_diagnostics()
            completion = [r for r in report.results if r.check_name == "completion"][0]
            self.assertEqual(completion.status, "fail")
            self.assertEqual(completion.error_classification, "malformed")
            self.assertEqual(completion.http_status, 200)

    def test_ollama_tags_malformed_json_is_failure(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/api/tags", {"status": 200, "body": "{broken json"})
            srv.set_route("/api/generate", {"status": 200, "body": {"response": "hi"}})
            cfg = make_config(ollama_endpoint=ep)
            adapter = OllamaAdapter(cfg, local_gate(ep))
            report = adapter.run_diagnostics()
            inventory = [r for r in report.results if r.check_name == "model_inventory"][0]
            self.assertEqual(inventory.status, "fail")
            self.assertEqual(inventory.error_classification, "malformed")
            self.assertEqual(inventory.http_status, 200)

    def test_empty_body_is_malformed_not_empty_inventory(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {"status": 200, "body": ""})
            cfg = make_config(nvidia_nim_endpoint=ep)
            adapter = NVIDIANAdapter(cfg, local_gate(ep))
            report = adapter.run_diagnostics()
            inventory = [r for r in report.results if r.check_name == "model_inventory"][0]
            self.assertEqual(inventory.status, "fail")
            self.assertEqual(inventory.error_classification, "malformed")


if __name__ == "__main__":
    unittest.main()
