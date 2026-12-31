"""Tests for HealthcheckConfig."""

import os
import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.config import (
    HealthcheckConfig,
    CONNECTIVITY_OFFLINE,
    CONNECTIVITY_LOCAL,
    CONNECTIVITY_ONLINE,
)


class TestHealthcheckConfig(unittest.TestCase):
    def test_defaults_offline(self):
        cfg = HealthcheckConfig()
        self.assertEqual(cfg.mode, CONNECTIVITY_OFFLINE)
        self.assertTrue(cfg.is_offline())
        self.assertFalse(cfg.is_online())
        self.assertFalse(cfg.is_local())

    def test_from_env_mode(self):
        os.environ["AAHC_CONNECTIVITY_MODE"] = "ONLINE"
        try:
            cfg = HealthcheckConfig.from_env()
            self.assertEqual(cfg.mode, CONNECTIVITY_ONLINE)
            self.assertTrue(cfg.is_online())
        finally:
            del os.environ["AAHC_CONNECTIVITY_MODE"]

    def test_redacted_copy_hides_keys(self):
        os.environ["AAHC_NVIDIA_NIM_API_KEY"] = "nvapi-secret123"
        os.environ["AAHC_OPENAI_COMPAT_API_KEY"] = "sk-secret456"
        try:
            cfg = HealthcheckConfig.from_env()
            red = cfg.redacted_copy()
            self.assertEqual(red.nvidia_nim_api_key, "[REDACTED]")
            self.assertEqual(red.openai_compat_api_key, "[REDACTED]")
            self.assertEqual(cfg.nvidia_nim_api_key, "nvapi-secret123")
        finally:
            del os.environ["AAHC_NVIDIA_NIM_API_KEY"]
            del os.environ["AAHC_OPENAI_COMPAT_API_KEY"]

    def test_boolean_env_parsing(self):
        os.environ["AAHC_ENABLE_GPU"] = "0"
        os.environ["AAHC_ENABLE_BENCHMARKS"] = "1"
        try:
            cfg = HealthcheckConfig.from_env()
            self.assertFalse(cfg.enable_gpu)
            self.assertTrue(cfg.enable_benchmarks)
        finally:
            del os.environ["AAHC_ENABLE_GPU"]
            del os.environ["AAHC_ENABLE_BENCHMARKS"]

    def test_unsafe_endpoint_with_credentials_rejected(self):
        os.environ["AAHC_NVIDIA_NIM_ENDPOINT"] = "http://user:pass@example.com/v1"
        try:
            with self.assertRaises(ValueError):
                HealthcheckConfig.from_env()
        finally:
            del os.environ["AAHC_NVIDIA_NIM_ENDPOINT"]

    def test_safe_endpoint_accepted(self):
        os.environ["AAHC_NVIDIA_NIM_ENDPOINT"] = "https://integrate.api.nvidia.com/v1"
        try:
            cfg = HealthcheckConfig.from_env()
            self.assertEqual(cfg.nvidia_nim_endpoint, "https://integrate.api.nvidia.com/v1")
        finally:
            del os.environ["AAHC_NVIDIA_NIM_ENDPOINT"]


if __name__ == "__main__":
    unittest.main()
