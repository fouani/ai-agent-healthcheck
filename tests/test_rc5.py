"""Regression coverage for independent RC4 security findings; synthetic fixtures only."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ai_agent_healthcheck.cli import main
from ai_agent_healthcheck.config import HealthcheckConfig
from ai_agent_healthcheck.gpu import inspect_gpus
from ai_agent_healthcheck.providers.base import JsonProviderAdapter
from ai_agent_healthcheck.reports import (console_report, print_console, json_report, csv_report,
                                           write_json_file, write_csv_file)
from ai_agent_healthcheck.result import DiagnosticSummary, ProviderReport, DiagnosticResult
from ai_agent_healthcheck.security import has_embedded_secrets, redact_text
from tests.conftest import MockServer


class RC5(unittest.TestCase):
    def run_cli(self, srv):
        with tempfile.TemporaryDirectory() as folder:
            jp, cp = Path(folder) / "report.json", Path(folder) / "report.csv"
            stdout = io.StringIO()
            with patch.dict(os.environ, {"AAHC_NVIDIA_NIM_ENDPOINT": srv.base_url,
                                         "AAHC_ENABLE_GPU": "0"}, clear=True), contextlib.redirect_stdout(stdout):
                code = main(["--mode", "ONLINE", "--max-retries", "0",
                             "--json", str(jp), "--csv", str(cp)])
            return code, json.loads(jp.read_text(encoding="utf-8")), cp.read_text(encoding="utf-8"), stdout.getvalue()

    def test_token_count_boundaries(self):
        extract = JsonProviderAdapter._extract_token_usage
        for value in [0, 1, 2**53-1, 42.0]:
            self.assertEqual(extract({"usage": {"total_tokens": value}}), int(value))
        for value in [10**400, -(10**400), 2**53, 1.5, True, -1, float("nan"), float("inf"), "8"]:
            with self.subTest(value=repr(value)):
                self.assertIsNone(extract({"usage": {"total_tokens": value}}))
                self.assertIsNone(extract({"tokens": value}))

    def test_huge_token_count_cli(self):
        with MockServer() as srv:
            srv.set_route("/v1/models", {"body": {"data": [{"id": "fixture-model"}]}})
            srv.set_route("/v1/chat/completions", {"body": {"choices": [{"message": {"content": "ok"},
                               "finish_reason": "stop"}], "usage": {"total_tokens": 10**400}}})
            code, report, csv, console = self.run_cli(srv)
            self.assertEqual(code, 0)
            self.assertNotIn("reported_total_tokens", json.dumps(report))
            self.assertIn("Completion returned usable text", console)
            self.assertIn("completion", csv)

    def test_surrogate_finish_reason_cli(self):
        with MockServer() as srv:
            srv.set_route("/v1/models", {"body": {"data": [{"id": "fixture-model"}]}})
            srv.set_route("/v1/chat/completions", {"body": {"choices": [{"message": {"content": "ok"},
                               "finish_reason": "\ud800"}]}})
            code, report, csv, console = self.run_cli(srv)
            self.assertEqual(code, 1)
            for output in [json.dumps(report), csv, console]:
                self.assertIn("malformed JSON", output)
                self.assertNotIn("\ud800", output)

    def test_surrogate_key_and_nested_value_rejected(self):
        for body in [{"\udfff": 1}, {"data": [{"id": "valid", "unused": ["\ud800"]}]}]:
            with MockServer() as srv:
                srv.set_route("/v1/models", {"body": body})
                code, report, csv, console = self.run_cli(srv)
                self.assertEqual(code, 1)
                self.assertIn("malformed JSON", console)
                self.assertEqual(srv.call_log()[0]["path"], "/v1/models")

    def test_valid_unicode_pair_and_arabic(self):
        with MockServer() as srv:
            srv.set_route("/v1/models", {"body": {"data": [{"id": "نموذج😀"}]}})
            srv.set_route("/v1/chat/completions", {"body": {"choices": [{"message": {"content": "مرحبا😀"},
                               "finish_reason": "stop"}]}})
            code, report, csv, console = self.run_cli(srv)
            self.assertEqual(code, 0)
            self.assertIn("نموذج😀", csv)
            self.assertIn("نموذج😀", json.dumps(report, ensure_ascii=False))

    def test_modern_credentials_blocked_and_redacted(self):
        for token in ["sk-" + "proj-" + "Synthetic_" * 5, "github_" + "pat_" + "Synthetic_" * 5,
                      "sk-" + "svcacct-" + "Synthetic_" * 5]:
            self.assertTrue(has_embedded_secrets(token))
            self.assertEqual(redact_text(token), "[REDACTED]")
            with self.assertRaises(ValueError):
                HealthcheckConfig(synthetic_prompt=token).validate()
            with MockServer() as srv:
                srv.set_route("/v1/models", {"body": {"data": [{"id": token}]}})
                code, report, csv, console = self.run_cli(srv)
                self.assertEqual(code, 1)
                self.assertEqual(len(srv.call_log()), 1)
                for output in [json.dumps(report), csv, console]:
                    self.assertNotIn(token, output)
                    self.assertNotIn("Synthetic_", output)

    def summary(self):
        summary = DiagnosticSummary()
        prov = ProviderReport("fixture", "")
        prov.add(DiagnosticResult("fixture", "", "test", "warn", message="Arabic: مرحبا; bad: \ud800",
                                  details={"\udfff": "\ud800"}))
        summary.add_provider(prov)
        return summary

    def test_direct_report_unicode_safe(self):
        summary = self.summary()
        for content in [json_report(summary, None), csv_report(summary), console_report(summary, None)]:
            content.encode("utf-8")
            self.assertIn("مرحبا", content)
            self.assertNotIn("\ud800", content)
        json.loads(json_report(summary, None))

    def test_non_utf8_console(self):
        buffer = io.BytesIO()
        stream = io.TextIOWrapper(buffer, encoding="ascii")
        print_console(self.summary(), None, stream)
        self.assertIn(b"\\u", buffer.getvalue())
        stream.detach()

    def test_atomic_report_failure_preserves_destination(self):
        for extension, writer in [("json", lambda s,p: write_json_file(s,None,p)),
                                  ("csv", write_csv_file)]:
            with tempfile.TemporaryDirectory() as folder:
                dest = Path(folder) / ("report." + extension)
                dest.write_bytes(b"original")
                with patch("ai_agent_healthcheck.reports.os.replace", side_effect=OSError("fixture")):
                    with self.assertRaises(OSError):
                        writer(self.summary(), str(dest))
                self.assertEqual(dest.read_bytes(), b"original")
                self.assertEqual(list(Path(folder).iterdir()), [dest])
                writer(self.summary(), str(dest))
                self.assertNotEqual(dest.read_bytes(), b"original")

    def test_gpu_minimal_environment_and_resolved_path(self):
        with patch.dict(os.environ, {"PATH": "fixture-path", "SYSTEMROOT": "fixture-system",
                                    "PROGRAMFILES": "fixture-program-files", "AAHC_NVIDIA_NIM_API_KEY": "fixture-secret",
                                    "OPENAI_API_KEY": "fixture-secret-2", "OTHER_SECRET": "fixture-secret-3",
                                    "LD_PRELOAD": "fixture-injection"}, clear=True), \
             patch("ai_agent_healthcheck.gpu.shutil.which", return_value="relative/nvidia-smi"), \
             patch("ai_agent_healthcheck.gpu.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = "0,fixture GPU,1,100,10,90,40,fixture driver"
            self.assertEqual(len(inspect_gpus()), 1)
            self.assertEqual(run.call_args.args[0][0], os.path.abspath("relative/nvidia-smi"))
            self.assertEqual(run.call_args.kwargs["env"], {"PATH": "fixture-path", "SYSTEMROOT": "fixture-system", "PROGRAMFILES": "fixture-program-files"})
            self.assertEqual(run.call_args.kwargs["errors"], "replace")
