"""Regression tests for AH-06: exact credential redaction everywhere.

JSON report, console report, CSV report, and error messages must redact the
actual configured API key values — not just regex-matched patterns. Covers
model identifiers, endpoint URLs, and nested result data.

No real secrets are used: fixture keys are chosen so they match no secret
regex, so redaction can only come from exact-value replacement.
"""

import json
import sys
import unittest
from typing import Optional

sys.path.insert(0, "src")

from ai_agent_healthcheck.config import HealthcheckConfig
from ai_agent_healthcheck.connectivity import ConnectivityGate
from ai_agent_healthcheck.providers import NVIDIANAdapter
from ai_agent_healthcheck.reports import console_report, csv_report, json_report
from ai_agent_healthcheck.result import DiagnosticResult, DiagnosticSummary, ProviderReport
from ai_agent_healthcheck.security import redact_configured_credentials
from tests.conftest import MockServer

# Fixture keys that match NO secret regex pattern, so only exact-value
# replacement can redact them.
NIM_KEY = "hc-nim-alpha-key-99"
OPENAI_KEY = "hc-openai-beta-key-99"

API_KEYS = {
    "nvidia_nim_api_key": NIM_KEY,
    "openai_compat_api_key": OPENAI_KEY,
}


def _redact_message(text: str) -> str:
    """Mirror BaseProviderAdapter._result message redaction."""
    return redact_configured_credentials(text, API_KEYS)


def _redact_details(details: Optional[dict]) -> dict:
    """Mirror BaseProviderAdapter._redact_details exact-value redaction."""
    if not details:
        return {}
    text = redact_configured_credentials(json.dumps(details, ensure_ascii=False), API_KEYS)
    return json.loads(text)


def make_config(**overrides):
    cfg = HealthcheckConfig(
        mode="LOCAL",
        request_timeout_seconds=5,
        max_retries=1,
    )
    cfg.nvidia_nim_api_key = NIM_KEY
    cfg.openai_compat_api_key = OPENAI_KEY
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def make_summary():
    pr = ProviderReport(provider="NVIDIA NIM", endpoint="https://nim.example.com/v1")
    pr.add(DiagnosticResult(
        provider="NVIDIA NIM",
        endpoint="https://nim.example.com/v1",
        check_name="model_inventory",
        status="fail",
        message=_redact_message(f"call failed with key {NIM_KEY}"),
        http_status=400,
        model="nim/healthcheck",
        details=_redact_details({
            "nested": {"credentials": NIM_KEY, "token": OPENAI_KEY},
            "endpoint_url": f"https://nim.example.com/v1?key={NIM_KEY}",
            "models": ["model-a", NIM_KEY],
        }),
    ))
    s = DiagnosticSummary(mode="LOCAL")
    s.add_provider(pr)
    return s


class TestExactCredentialRedaction(unittest.TestCase):
    def test_exact_values_are_redacted_not_only_regex_patterns(self):
        # Sanity: the fixture keys match no built-in secret pattern, so regex
        # redaction alone leaves them intact; only exact-value replacement
        # redacts them.
        from ai_agent_healthcheck.security import redact_text

        self.assertEqual(redact_text(NIM_KEY), NIM_KEY)
        self.assertEqual(redact_text(OPENAI_KEY), OPENAI_KEY)
        self.assertEqual(
            redact_configured_credentials(f"key={NIM_KEY}", {"k": NIM_KEY}),
            "key=[REDACTED]",
        )
        self.assertNotIn(NIM_KEY, redact_configured_credentials(f"key={NIM_KEY}", {"k": NIM_KEY}))

    def test_json_report_redacts_exact_configured_keys(self):
        summary = make_summary()
        out = json_report(summary, make_config().redacted_copy())
        self.assertNotIn(NIM_KEY, out)
        self.assertNotIn(OPENAI_KEY, out)
        self.assertIn("[REDACTED]", out)
        json.loads(out)  # must remain valid JSON

    def test_console_report_redacts_exact_configured_keys(self):
        summary = make_summary()
        out = console_report(summary, make_config().redacted_copy())
        self.assertNotIn(NIM_KEY, out)
        self.assertNotIn(OPENAI_KEY, out)
        self.assertIn("[REDACTED]", out)

    def test_csv_report_redacts_exact_configured_keys(self):
        summary = make_summary()
        out = csv_report(summary)
        self.assertNotIn(NIM_KEY, out)
        self.assertNotIn(OPENAI_KEY, out)
        self.assertIn("[REDACTED]", out)

    def test_adapter_error_messages_redact_exact_keys(self):
        with MockServer() as srv:
            ep = srv.base_url
            srv.set_route(
                "/v1/models",
                {
                    "status": 400,
                    "body": {"detail": f"invalid key {NIM_KEY}"},
                },
            )
            cfg = make_config(nvidia_nim_endpoint=ep)
            gate = ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({ep}))
            adapter = NVIDIANAdapter(cfg, gate)
            report = adapter.run_diagnostics()
            inventory = [r for r in report.results if r.check_name == "model_inventory"][0]
            self.assertNotIn(NIM_KEY, inventory.message)
            self.assertIn("[REDACTED]", inventory.message)

    def test_nested_result_data_redacts_exact_keys(self):
        summary = make_summary()
        pr = summary.providers[0]
        result = pr.results[0]
        self.assertEqual(result.details["nested"]["credentials"], "[REDACTED]")
        self.assertEqual(result.details["nested"]["token"], "[REDACTED]")
        self.assertEqual(result.details["models"][1], "[REDACTED]")
        self.assertIn("[REDACTED]", result.details["endpoint_url"])


if __name__ == "__main__":
    unittest.main()
