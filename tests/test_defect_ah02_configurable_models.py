"""Regression tests for AH-02: configurable model identifiers.

Each adapter must send its own configured model in the request body:
  NVIDIANAdapter        -> config.nvidia_nim_model
  OpenAICompatibleAdapter -> config.openai_compat_model
  OllamaAdapter         -> config.ollama_model
  LlamaCppAdapter       -> config.llamacpp_model

All requests go to localhost mocks — no API keys, no internet.
"""

import json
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


class TestConfigurableModels(unittest.TestCase):
    def _completion_body(self, srv, path):
        for call in srv.call_log():
            if call["path"] == path:
                return json.loads(call["body"])
        raise AssertionError(f"no request made to {path}")

    def test_nim_uses_nvidia_nim_model(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {"status": 200, "body": {"data": []}})
            srv.set_route(
                "/v1/chat/completions",
                {"status": 200, "body": {"choices": [{"message": {"content": "hi"}}]}},
            )
            cfg = make_config(
                nvidia_nim_endpoint=ep,
                nvidia_nim_model="custom-nim-model",
            )
            adapter = NVIDIANAdapter(cfg, local_gate(ep))
            adapter.run_diagnostics()
            body = self._completion_body(srv, "/v1/chat/completions")
            self.assertEqual(body["model"], "custom-nim-model")

    def test_openai_compat_uses_openai_compat_model(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/v1/models", {"status": 200, "body": {"data": []}})
            srv.set_route(
                "/v1/chat/completions",
                {"status": 200, "body": {"choices": [{"message": {"content": "hi"}}]}},
            )
            cfg = make_config(
                openai_compat_endpoint=ep,
                openai_compat_model="custom-openai-model",
            )
            adapter = OpenAICompatibleAdapter(cfg, local_gate(ep))
            adapter.run_diagnostics()
            body = self._completion_body(srv, "/v1/chat/completions")
            self.assertEqual(body["model"], "custom-openai-model")

    def test_ollama_uses_ollama_model(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/api/tags", {"status": 200, "body": {"models": []}})
            srv.set_route(
                "/api/generate",
                {"status": 200, "body": {"response": "hi"}},
            )
            cfg = make_config(
                ollama_endpoint=ep,
                ollama_model="custom-ollama-model",
            )
            adapter = OllamaAdapter(cfg, local_gate(ep))
            adapter.run_diagnostics()
            body = self._completion_body(srv, "/api/generate")
            self.assertEqual(body["model"], "custom-ollama-model")

    def test_llamacpp_uses_llamacpp_model(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route("/health", {"status": 200, "body": {"status": "ok"}})
            srv.set_route("/v1/models", {"status": 200, "body": {"data": []}})
            srv.set_route(
                "/v1/completions",
                {"status": 200, "body": {"content": "hi"}},
            )
            cfg = make_config(
                llamacpp_endpoint=ep,
                llamacpp_model="custom-llamacpp-model",
            )
            adapter = LlamaCppAdapter(cfg, local_gate(ep))
            adapter.run_diagnostics()
            body = self._completion_body(srv, "/v1/completions")
            self.assertEqual(body["model"], "custom-llamacpp-model")


if __name__ == "__main__":
    unittest.main()
