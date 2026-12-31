"""Tests for secret redaction and security controls."""

import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.security import (
    redact_text,
    redact_dict,
    has_embedded_secrets,
    validate_no_embedded_secrets,
    is_safe_endpoint,
)


class TestSecurity(unittest.TestCase):
    def test_redact_text_bearer(self):
        self.assertIn("[REDACTED]", redact_text("Authorization: Bearer nvapi-secret1234567890abcdef"))
        self.assertNotIn("nvapi-secret", redact_text("Authorization: Bearer nvapi-secret1234567890abcdef"))

    def test_redact_text_openai_key(self):
        out = redact_text("key=sk-abcd1234567890abcdef1234567890ab")
        self.assertIn("[REDACTED]", out)
        self.assertNotIn("sk-abcd", out)

    def test_redact_text_nvidia_key(self):
        out = redact_text("nvapi-xyz1234567890abcdef1234567890ab")
        self.assertIn("[REDACTED]", out)
        self.assertNotIn("nvapi-xyz", out)

    def test_redact_dict_nested(self):
        data = {"auth": {"key": "sk-secret1234567890abcdef1234"}, "url": "https://example.com"}
        out = redact_dict(data)
        self.assertEqual(out["auth"]["key"], "[REDACTED]")
        self.assertEqual(out["url"], "https://example.com")

    def test_has_embedded_secrets(self):
        self.assertTrue(has_embedded_secrets("Authorization: Bearer nvapi-secret1234567890abcdef"))
        self.assertTrue(has_embedded_secrets("sk-abcd1234567890abcdef1234567890ab"))
        self.assertFalse(has_embedded_secrets("https://example.com/v1/models"))

    def test_validate_no_embedded_secrets_raises(self):
        with self.assertRaises(ValueError):
            validate_no_embedded_secrets("sk-abcd1234567890abcdef1234567890ab", context="report")

    def test_validate_no_embedded_secrets_clean(self):
        # should not raise
        validate_no_embedded_secrets("https://example.com/v1/models", context="report")

    def test_is_safe_endpoint(self):
        self.assertTrue(is_safe_endpoint("https://example.com/v1/models"))
        self.assertTrue(is_safe_endpoint(""))
        self.assertFalse(is_safe_endpoint("http://user:pass@example.com/"))


if __name__ == "__main__":
    unittest.main()
