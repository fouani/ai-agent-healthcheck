"""Regression tests for AH-03: LOCAL mode end-to-end.

In LOCAL mode the orchestrator must actually contact a configured local
endpoint (not skip it), and must block any endpoint that is not explicitly
configured/allowlisted.

All requests go to localhost mocks — no API keys, no internet.
"""

import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.config import HealthcheckConfig
from ai_agent_healthcheck.connectivity import ConnectivityGate
from ai_agent_healthcheck.orchestrator import run_healthcheck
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


class TestLocalMode(unittest.TestCase):
    def test_local_mode_contacts_configured_endpoint_via_orchestrator(self):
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
            cfg = make_config(nvidia_nim_endpoint=ep)
            summary = run_healthcheck(cfg)
            nim = next(p for p in summary.providers if p.provider == "NVIDIA NIM")
            # The configured local endpoint was contacted, not skipped.
            inventory = [r for r in nim.results if r.check_name == "model_inventory"][0]
            self.assertEqual(inventory.status, "ok")
            self.assertEqual(inventory.http_status, 200)
            self.assertEqual(summary.overall_status, "ok")

    def test_local_mode_blocks_endpoint_not_allowlisted(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route(
                "/v1/models",
                {"status": 200, "body": {"data": []}},
            )
            cfg = make_config(nvidia_nim_endpoint=ep)
            # Endpoint configured, but the gate does not allow it: blocked.
            gate = ConnectivityGate(mode="LOCAL")  # empty allowlist
            adapter = NVIDIANAdapter(cfg, gate)
            report = adapter.run_diagnostics()
            conn = [r for r in report.results if r.check_name == "connectivity"][0]
            self.assertEqual(conn.status, "skipped")
            self.assertEqual(report.overall_status, "skipped")
            # Nothing was sent to the mock server.
            self.assertEqual(srv.call_log(), [])

    def test_local_mode_with_no_endpoints_skips_every_provider(self):
        cfg = make_config()  # no endpoints configured
        summary = run_healthcheck(cfg)
        self.assertEqual(summary.overall_status, "skipped")
        for provider in summary.providers:
            self.assertEqual(provider.overall_status, "skipped")
            for result in provider.results:
                self.assertEqual(result.status, "skipped")

    def test_connectivity_gate_local_blocks_external_endpoint(self):
        gate = ConnectivityGate(mode="LOCAL")
        self.assertFalse(gate.may_contact("https://api.example.com/v1"))
        self.assertFalse(gate.may_contact("http://127.0.0.1:9/"))
        self.assertIn("not explicitly configured", gate.refusal_reason("https://api.example.com/v1"))


if __name__ == "__main__":
    unittest.main()
