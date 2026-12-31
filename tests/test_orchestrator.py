"""Tests for the orchestrator."""

import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.config import HealthcheckConfig
from ai_agent_healthcheck.orchestrator import run_healthcheck


class TestOrchestrator(unittest.TestCase):
    def test_offline_run_all_skip(self):
        cfg = HealthcheckConfig(mode="OFFLINE")
        summary = run_healthcheck(cfg)
        self.assertEqual(summary.mode, "OFFLINE")
        self.assertEqual(len(summary.providers), 6)
        for p in summary.providers:
            self.assertEqual(p.overall_status, "skipped")

    def test_local_run_no_endpoints_all_skip(self):
        cfg = HealthcheckConfig(mode="LOCAL")
        summary = run_healthcheck(cfg)
        self.assertEqual(summary.overall_status, "skipped")

    def test_summary_has_providers(self):
        cfg = HealthcheckConfig(mode="OFFLINE")
        summary = run_healthcheck(cfg)
        names = {p.provider for p in summary.providers}
        self.assertEqual(names, {"NVIDIA NIM", "OpenAI-Compatible", "llama.cpp",
                                 "Ollama", "Hermes Agent", "OpenUltron"})


if __name__ == "__main__":
    unittest.main()
