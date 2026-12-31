"""Additional regression tests: retry reset, free VRAM, empty configuration.

- Retry accounting can be reset per HTTP request via BackoffScheduler.reset()
  (and the adapter exposes the ledger through scheduler.attempts).
- GPU reports exported by the orchestrator include free VRAM.
- Empty configuration summaries do not break console/JSON/CSV reports.

No API keys, no internet, no live models, no GPUs required.
"""

import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, "src")

from ai_agent_healthcheck.config import HealthcheckConfig
from ai_agent_healthcheck.connectivity import ConnectivityGate
from ai_agent_healthcheck.gpu import inspect_gpus
from ai_agent_healthcheck.orchestrator import run_healthcheck
from ai_agent_healthcheck.providers import NVIDIANAdapter
from ai_agent_healthcheck.reports import console_report, csv_report, json_report
from ai_agent_healthcheck.result import DiagnosticSummary
from tests.conftest import MockServer


def make_config(**overrides):
    cfg = HealthcheckConfig(
        mode="LOCAL",
        request_timeout_seconds=5,
        max_retries=0,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def local_gate(ep):
    return ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({ep}))


GPU_LINE = "0,NVIDIA Test GPU, 35, 24576, 8192, 16384, 58, 535.104"


class TestAdditionalRegression(unittest.TestCase):
    def test_retry_accounting_resets_per_http_request(self):
        with MockServer() as srv:
            ep = srv.base_url
            cfg = make_config(nvidia_nim_endpoint=ep)
            adapter = NVIDIANAdapter(cfg, local_gate(ep))
            srv.set_route("/v1/models", {"status": 500, "body": {"error": "test"}})
            for _ in range(3):
                adapter._fetch_json(ep + "/v1/models")
                self.assertEqual(len(adapter.scheduler.attempts), 1)
            self.assertEqual(len(srv.call_log()), 3)
            adapter.scheduler.reset()
            self.assertEqual(adapter.scheduler.attempts, [])

    def test_gpu_report_includes_free_vram(self):
        with patch(
            "ai_agent_healthcheck.gpu.shutil.which", return_value="/usr/bin/nvidia-smi"
        ), patch(
            "ai_agent_healthcheck.gpu.subprocess.run"
        ) as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stdout = GPU_LINE
            gpus = inspect_gpus()
            self.assertEqual(len(gpus), 1)
            self.assertEqual(gpus[0]["vram_free_mb"], 16384)
            self.assertEqual(gpus[0]["vram_used_mb"], 8192)
            self.assertEqual(gpus[0]["vram_total_mb"], 24576)

    def test_orchestrator_gpu_summary_exports_free_vram(self):
        cfg = HealthcheckConfig(mode="OFFLINE", enable_gpu=True)
        with patch(
            "ai_agent_healthcheck.gpu.shutil.which", return_value="/usr/bin/nvidia-smi"
        ), patch(
            "ai_agent_healthcheck.gpu.subprocess.run"
        ) as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stdout = GPU_LINE
            summary = run_healthcheck(cfg)
            self.assertEqual(len(summary.gpu), 1)
            self.assertEqual(summary.gpu[0]["vram_free_mb"], 16384)

    def test_empty_configuration_summary_does_not_break_reports(self):
        summary = DiagnosticSummary(mode="OFFLINE")
        # Empty config dict and None config must not raise.
        out = console_report(summary, {})
        self.assertIn("(no configuration fields)", out)
        out = console_report(summary, None)
        self.assertIn("(no configuration fields)", out)
        data = json_report(summary, None)
        import json as _json

        _json.loads(data)
        data = json_report(summary, {})
        _json.loads(data)
        csv_report(summary)  # must not raise


if __name__ == "__main__":
    unittest.main()
