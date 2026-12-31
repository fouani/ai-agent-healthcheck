"""AI Agent Healthcheck — orchestrator.

Runs all enabled provider adapters, GPU diagnostics, and benchmarks,
then assembles a DiagnosticSummary.
"""

from __future__ import annotations

from typing import Optional

from .config import HealthcheckConfig
from .connectivity import ConnectivityGate
from .gpu import gpu_summary
from .result import DiagnosticSummary, ProviderReport
from .providers import (
    LlamaCppAdapter,
    NVIDIANAdapter,
    OllamaAdapter,
    OpenAICompatibleAdapter,
    OpenUltronProbe,
    HermesAgentProbe,
)
from .benchmarks import BenchmarkSuite


def build_providers(config: HealthcheckConfig, gate: ConnectivityGate):
    """Build the ordered list of provider adapters to run."""
    adapters = [
        NVIDIANAdapter(config, gate),
        OpenAICompatibleAdapter(config, gate),
        LlamaCppAdapter(config, gate),
        OllamaAdapter(config, gate),
        HermesAgentProbe(config, gate),
        OpenUltronProbe(config, gate),
    ]
    return adapters


def run_healthcheck(config: Optional[HealthcheckConfig] = None) -> DiagnosticSummary:
    """Execute the full healthcheck and return a DiagnosticSummary."""
    if config is None:
        config = HealthcheckConfig.from_env()

    config.validate()
    summary = DiagnosticSummary(mode=config.mode)
    gate = ConnectivityGate(mode=config.mode)

    # AH-03: In LOCAL mode, populate the allowlist with all configured
    # endpoints so LOCAL mode works for configured local endpoints but
    # still blocks external ones.
    if config.is_local():
        configured = config.configured_endpoints()
        gate.allowed_endpoints = frozenset(configured.values())

    adapters = build_providers(config, gate)
    for adapter in adapters:
        report: ProviderReport = adapter.run_diagnostics()
        summary.add_provider(report)

    if config.enable_gpu:
        gpu_data = gpu_summary()
        summary.gpu = [
            {
                "index": g["index"],
                "name": g["name"],
                "vram_used_mb": g["vram_used_mb"],
                "vram_total_mb": g["vram_total_mb"],
                "vram_free_mb": g.get("vram_free_mb"),  # include free VRAM
                "utilization_percent": g["utilization_percent"],
                "temperature_celsius": g["temperature_celsius"],
                "driver_version": g["driver_version"],
            }
            for g in gpu_data["gpus"]
        ]

    if config.enable_benchmarks:
        from .providers.base import RequestBudget
        budget = RequestBudget(config.benchmark_request_budget, config.benchmark_wait_budget_seconds)
        for adapter in adapters:
            if not adapter.is_configured() or not getattr(adapter, "completion_path", None):
                continue
            if any(r.http_status in (401, 403, 429) for r in summary.providers[adapters.index(adapter)].results):
                continue
            suite = BenchmarkSuite(config, adapter, budget)
            summary.benchmarks.extend(suite.to_dicts())

    return summary
