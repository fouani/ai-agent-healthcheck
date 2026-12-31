"""Tests for the CLI."""

import sys
import unittest

sys.path.insert(0, "src")

from ai_agent_healthcheck.cli import main


class TestCLI(unittest.TestCase):
    def test_offline_mode_exit_zero(self):
        rc = main(["--mode", "OFFLINE", "--quiet"])
        self.assertEqual(rc, 0)

    def test_local_mode_exit_zero(self):
        rc = main(["--mode", "LOCAL", "--quiet"])
        self.assertEqual(rc, 0)

    def test_online_mode_no_endpoints_exit_zero(self):
        # ONLINE mode with no configured endpoints -> all providers skipped -> exit 0.
        # Name is historical; behavior is intentional (skipped, not error).
        rc = main(["--mode", "ONLINE", "--quiet"])
        self.assertEqual(rc, 0)

    def test_json_and_csv_output(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            jp = os.path.join(d, "report.json")
            cp = os.path.join(d, "report.csv")
            rc = main(["--mode", "OFFLINE", "--quiet", "--json", jp, "--csv", cp])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(jp))
            self.assertTrue(os.path.exists(cp))
            import json as _json
            with open(jp) as f:
                data = _json.load(f)
            self.assertIn("diagnostic_summary", data)


if __name__ == "__main__":
    unittest.main()
