"""Regression tests for AH-07: endpoint URL structure validation.

ftp:// URLs are rejected, http://user:pass@host is rejected, and valid
https:// URLs are accepted. Validation happens in
HealthcheckConfig.from_env() via validate_endpoint_structure().

No network involved.
"""

import os
import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.config import HealthcheckConfig
from ai_agent_healthcheck.security import validate_endpoint_structure


class TestEndpointValidation(unittest.TestCase):
    def _env_endpoint(self, url):
        os.environ["AAHC_NVIDIA_NIM_ENDPOINT"] = url
        try:
            return HealthcheckConfig.from_env()
        finally:
            del os.environ["AAHC_NVIDIA_NIM_ENDPOINT"]

    def test_ftp_scheme_rejected(self):
        with self.assertRaises(ValueError):
            self._env_endpoint("ftp://example.com/v1")

    def test_embedded_credentials_rejected(self):
        with self.assertRaises(ValueError):
            self._env_endpoint("http://user:pass@example.com/v1")

    def test_https_valid_endpoint_accepted(self):
        cfg = self._env_endpoint("https://api.example.com/v1")
        self.assertEqual(cfg.nvidia_nim_endpoint, "https://api.example.com/v1")

    def test_validate_endpoint_structure_rejects_ftp(self):
        with self.assertRaises(ValueError):
            validate_endpoint_structure("ftp://example.com/v1")

    def test_validate_endpoint_structure_rejects_userinfo(self):
        with self.assertRaises(ValueError):
            validate_endpoint_structure("http://user:pass@example.com/v1")

    def test_validate_endpoint_structure_accepts_https(self):
        self.assertEqual(
            validate_endpoint_structure("https://api.example.com/v1"),
            "https://api.example.com/v1",
        )


if __name__ == "__main__":
    unittest.main()
