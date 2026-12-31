"""Regression tests for AH-09: response completeness (finish_reason).

A completion response with finish_reason="length" (content truncated) is not a
complete success: it must be reported as "warn", not "ok".

All requests go to localhost mocks — no API keys, no internet.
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


def local_gate(ep):
    return ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({ep}))


class TestFinishReason(unittest.TestCase):
    def test_finish_reason_length_is_not_complete_success(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {"status": 200, "body": {"data": []}})
            srv.set_route(
                "/v1/chat/completions",
                {
                    "status": 200,
                    "body": {
                        "choices": [
                            {
                                "message": {"content": "truncated content"},
                                "finish_reason": "length",
                            }
                        ]
                    },
                },
            )
            cfg = make_config(nvidia_nim_endpoint=ep)
            adapter = NVIDIANAdapter(cfg, local_gate(ep))
            report = adapter.run_diagnostics()
            completion = [r for r in report.results if r.check_name == "completion"][0]
            self.assertEqual(completion.status, "warn")
            self.assertEqual(completion.details.get("finish_reason"), "length")
            self.assertIn("length", completion.message)
            self.assertNotEqual(completion.status, "ok")

    def test_finish_reason_stop_is_complete_success(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {"status": 200, "body": {"data": []}})
            srv.set_route(
                "/v1/chat/completions",
                {
                    "status": 200,
                    "body": {
                        "choices": [
                            {
                                "message": {"content": "full content"},
                                "finish_reason": "stop",
                            }
                        ]
                    },
                },
            )
            cfg = make_config(nvidia_nim_endpoint=ep)
            adapter = NVIDIANAdapter(cfg, local_gate(ep))
            report = adapter.run_diagnostics()
            completion = [r for r in report.results if r.check_name == "completion"][0]
            self.assertEqual(completion.status, "ok")
            self.assertEqual(completion.details.get("finish_reason"), "stop")


if __name__ == "__main__":
    unittest.main()
