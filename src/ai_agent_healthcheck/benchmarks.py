"""AI Agent Healthcheck — controlled synthetic benchmarks.

Benchmarks use synthetic prompts only. Cloud benchmarks require explicit opt-in
and enforce a request budget at the HTTP transport level (including retries).
Generated code is never executed. End-to-end latency / reported-token rates are
not labeled as "generation throughput".
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

from .config import HealthcheckConfig
from .providers.base import BaseProviderAdapter


@dataclass
class BenchmarkResult:
    name: str
    provider: str
    model: Optional[str]
    config: dict[str, Any]
    latency_ms: Optional[float]
    tokens_per_second: Optional[float]  # reported tokens / end-to-end latency, not pure generation throughput
    complete: bool
    error: Optional[str] = None
    observed: bool = True
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BenchmarkSuite:
    """Distinct synthetic completion probes with an actual transport budget."""
    TASKS = (
        ("response_latency", "Reply with OK."),
        ("simple_text_generation", "Write one short sentence about a blue square."),
        ("structured_json_output", 'Return only JSON: {"answer": 4}'),
        ("response_completeness", "Return exactly these three words: ALPHA BETA GAMMA"),
        ("coding_output_generation", "Return only Python source defining add(a, b) to add two numbers."),
    )

    def __init__(self, config, adapter, budget=None):
        from .providers.base import RequestBudget
        self.config, self.adapter = config, adapter
        self.budget = budget if budget is not None else RequestBudget(config.benchmark_request_budget, config.benchmark_wait_budget_seconds)
        self._results = []
        self._ran = False

    def run_all(self):
        import json
        import ast
        from .security import redact_value
        if self._ran:
            return list(self._results)
        self._ran = True
        if not self.config.enable_benchmarks or self.config.mode != "ONLINE":
            return []
        self.adapter.reset_http_requests()
        self.adapter.budget = self.budget
        stopped = False
        try:
            for name, prompt in self.TASKS:
                model = self.adapter.selected_model or getattr(self.config, self.adapter.config_prefix + "_model", None)
                error = None
                elapsed = rate = None
                ok = False
                details = {}
                if self.budget.remaining <= 0:
                    error = "benchmark request budget exhausted"
                elif stopped:
                    error = "benchmark stopped after provider rate limit or authentication failure"
                elif not getattr(self.adapter, "completion_path", None):
                    error = "completion benchmark not supported"
                else:
                    start = time.monotonic()
                    result, content = self.adapter.probe_completion(prompt, 128)
                    elapsed = round((time.monotonic() - start) * 1000, 2)
                    ok = result.status == "ok"
                    details = result.details
                    tokens = details.get("reported_total_tokens")
                    if tokens is not None and elapsed > 0:
                        rate = round(tokens / (elapsed / 1000), 2)
                    if ok and name == "structured_json_output":
                        try:
                            ok = json.loads(content) == {"answer": 4}
                        except (ValueError, RecursionError):
                            ok = False
                    elif ok and name == "response_completeness":
                        ok = content.strip() == "ALPHA BETA GAMMA"
                    elif ok and name == "coding_output_generation":
                        try:
                            tree = ast.parse(content)
                            ok = any(isinstance(node, ast.FunctionDef) and node.name == "add" for node in tree.body)
                        except (SyntaxError, ValueError, RecursionError):
                            ok = False
                    if not ok:
                        error = result.message if result.status != "ok" else "synthetic output validation failed"
                    stopped = result.http_status in (401, 403, 429)
                data = redact_value(dict(name=name, provider=self.adapter.name, model=model,
                    config={"prompt": prompt, "endpoint": self.adapter.endpoint(), "max_tokens": 128},
                    latency_ms=elapsed, tokens_per_second=rate, complete=ok, error=error,
                    observed=elapsed is not None, details=details), self.config.api_keys())
                self._results.append(BenchmarkResult(**data))
        finally:
            self.adapter.budget = None
        return list(self._results)

    def to_dicts(self):
        return [r.to_dict() for r in self.run_all()]
