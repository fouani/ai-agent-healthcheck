"""Regression tests for AH-01: base URL normalization.

An endpoint ending in /v1 (e.g. "https://api.example.com/v1") must produce
requests to ".../v1/models" — never ".../v1/v1/models". Tested via
NVIDIANAdapter against a mock server.

All requests go to localhost mocks — no API keys, no internet, no live models.
"""

import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.config import HealthcheckConfig
from ai_agent_healthcheck.connectivity import ConnectivityGate
from ai_agent_healthcheck.providers import NVIDIANAdapter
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


class TestBaseUrlNormalization(unittest.TestCase):
    def test_v1_endpoint_joins_models_once_not_twice(self):
        with MockServer() as srv:
            ep = srv.base_url + "/v1"
            srv.set_route(
                "/v1/models",
                {"status": 200, "body": {"data": [{"id": "nim/healthcheck"}]}},
            )
            srv.set_route(
                "/v1/chat/completions",
                {"status": 200, "body": {"choices": [{"message": {"content": "hi"}}]}},
            )
            cfg = make_config(nvidia_nim_endpoint=ep)
            gate = ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({ep}))
            adapter = NVIDIANAdapter(cfg, gate)
            report = adapter.run_diagnostics()
            self.assertEqual(report.overall_status, "ok")
            paths = [call["path"] for call in srv.call_log()]
            self.assertIn("/v1/models", paths)
            self.assertIn("/v1/chat/completions", paths)
            self.assertNotIn("/v1/v1/models", paths)
            self.assertNotIn("/v1/v1/chat/completions", paths)

    def test_endpoint_with_trailing_slash_still_joins_once(self):
        with MockServer() as srv:
            ep = srv.base_url + "/v1/"
            srv.set_route(
                "/v1/models",
                {"status": 200, "body": {"data": []}},
            )
            srv.set_route(
                "/v1/chat/completions",
                {"status": 200, "body": {"choices": [{"message": {"content": "hi"}}]}},
            )
            cfg = make_config(nvidia_nim_endpoint=ep)
            gate = ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({ep}))
            adapter = NVIDIANAdapter(cfg, gate)
            report = adapter.run_diagnostics()
            self.assertEqual(report.overall_status, "ok")
            paths = [call["path"] for call in srv.call_log()]
            self.assertEqual(paths.count("/v1/models"), 1)
            self.assertEqual(paths.count("/v1/chat/completions"), 1)

    def test_normalize_endpoint_does_not_double_path(self):
        cfg = make_config()
        adapter = NVIDIANAdapter(cfg, ConnectivityGate(mode="OFFLINE"))
        self.assertEqual(
            adapter._endpoint_url("https://api.example.com/v1/", "/v1/models"),
            "https://api.example.com/v1/models",
        )
        # An absolute request path replaces the base path entirely (urljoin
        # semantics): "/models" on base ".../v1" yields ".../models".
        self.assertEqual(
            adapter._endpoint_url("https://api.example.com/v1", "/models"),
            "https://api.example.com/models",
        )
        self.assertNotIn(
            "/v1/v1",
            adapter._endpoint_url("https://api.example.com/v1/", "/v1/models"),
        )


if __name__ == "__main__":
    unittest.main()
