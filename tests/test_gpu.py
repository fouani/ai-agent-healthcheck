"""Tests for NVIDIA GPU diagnostics (mock nvidia-smi / missing utility)."""

import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, "src")

from ai_agent_healthcheck.gpu import (
    nvidia_smi_available,
    inspect_gpus,
    gpu_summary,
)


class TestGPU(unittest.TestCase):
    @patch("ai_agent_healthcheck.gpu.shutil.which", return_value=None)
    def test_nvidia_smi_not_available(self, _):
        self.assertFalse(nvidia_smi_available())
        self.assertEqual(inspect_gpus(), [])
        self.assertFalse(gpu_summary()["nvidia_smi_available"])

    @patch("ai_agent_healthcheck.gpu.subprocess.run")
    @patch("ai_agent_healthcheck.gpu.shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_inspect_gpus_parses_multiple(self, _, mock_run):
        mock_run.return_value.stdout = (
            "0,NVIDIA GeForce RTX 4090, 35, 24576, 8192, 16384, 58, 535.104\n"
            "1,NVIDIA A100, 12, 81920, 40960, 40960, 64, 535.104\n"
        )
        mock_run.return_value.returncode = 0
        gpus = inspect_gpus()
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0]["index"], 0)
        self.assertEqual(gpus[0]["name"], "NVIDIA GeForce RTX 4090")
        self.assertEqual(gpus[0]["vram_total_mb"], 24576)
        self.assertEqual(gpus[0]["vram_used_mb"], 8192)
        self.assertEqual(gpus[0]["utilization_percent"], 35)
        self.assertEqual(gpus[0]["temperature_celsius"], 58)
        self.assertEqual(gpus[0]["driver_version"], "535.104")
        self.assertTrue(gpus[0]["observed"])
        self.assertEqual(gpus[1]["name"], "NVIDIA A100")

    @patch("ai_agent_healthcheck.gpu.subprocess.run")
    @patch("ai_agent_healthcheck.gpu.shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_nvidia_smi_nonzero_return(self, _, mock_run):
        mock_run.return_value.returncode = 1
        mock_run.return_value.stdout = ""
        self.assertEqual(inspect_gpus(), [])

    @patch("ai_agent_healthcheck.gpu.subprocess.run", side_effect=FileNotFoundError)
    @patch("ai_agent_healthcheck.gpu.shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_nvidia_smi_file_not_found(self, _, __):
        self.assertEqual(inspect_gpus(), [])


if __name__ == "__main__":
    unittest.main()
