"""Tests for connectivity mode gate."""

import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.connectivity import ConnectivityGate


class TestConnectivityGate(unittest.TestCase):
    def test_offline_blocks_all(self):
        gate = ConnectivityGate(mode="OFFLINE")
        self.assertFalse(gate.may_contact("https://example.com"))
        self.assertIn("OFFLINE", gate.refusal_reason("https://example.com"))

    def test_local_allows_only_configured(self):
        gate = ConnectivityGate(mode="LOCAL", allowed_endpoints=frozenset({"http://localhost:11434"}))
        self.assertTrue(gate.may_contact("http://localhost:11434"))
        self.assertFalse(gate.may_contact("https://api.example.com"))
        self.assertIn("not explicitly configured", gate.refusal_reason("https://api.example.com"))

    def test_online_allows_all(self):
        gate = ConnectivityGate(mode="ONLINE")
        self.assertTrue(gate.may_contact("https://anything.example.com"))


if __name__ == "__main__":
    unittest.main()
