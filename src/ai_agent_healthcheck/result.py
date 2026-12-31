"""AI Agent Healthcheck — shared diagnostic result schema."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Optional


@dataclass
class DiagnosticResult:
    """A single diagnostic observation for one provider/endpoint.

    Fields distinguish provider-reported facts (observed) from diagnostic
    assumptions (inferred by this toolkit).
    """

    provider: str
    endpoint: str
    check_name: str
    status: str  # ok | warn | fail | error | skipped
    latency_ms: Optional[float] = None
    http_status: Optional[int] = None
    model: Optional[str] = None
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    retry_count: int = 0
    retry_after_seconds: Optional[float] = None
    error_classification: Optional[str] = None  # auth | network | rate_limit | server | client | malformed | other

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiagnosticResult":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class ProviderReport:
    """Aggregated results for a single provider."""

    provider: str
    endpoint: str
    results: list[DiagnosticResult] = field(default_factory=list)

    @property
    def overall_status(self) -> str:
        if not self.results:
            return "skipped"
        order = {"fail": 4, "error": 4, "warn": 3, "ok": 2, "skipped": 1}
        return max(self.results, key=lambda r: order.get(r.status, 0)).status

    def add(self, result: DiagnosticResult) -> None:
        self.results.append(result)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "endpoint": self.endpoint,
            "overall_status": self.overall_status,
            "result_count": len(self.results),
            "results": [r.to_dict() for r in self.results],
        }


@dataclass
class DiagnosticSummary:
    """Top-level diagnostic report across all providers."""

    runs_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    mode: str = "OFFLINE"
    providers: list[ProviderReport] = field(default_factory=list)
    gpu: list[dict[str, Any]] = field(default_factory=list)
    benchmarks: list[dict[str, Any]] = field(default_factory=list)

    def add_provider(self, report: ProviderReport) -> None:
        self.providers.append(report)

    def to_dict(self) -> dict[str, Any]:
        return {
            "runs_at_utc": self.runs_at_utc,
            "mode": self.mode,
            "provider_count": len(self.providers),
            "overall_status": self.overall_status,
            "providers": [p.to_dict() for p in self.providers],
            "gpu": self.gpu,
            "benchmarks": [b.to_dict() if hasattr(b, "to_dict") else b for b in self.benchmarks],
        }

    @property
    def overall_status(self) -> str:
        if not self.providers:
            return "skipped"
        order = {"fail": 4, "error": 4, "warn": 3, "ok": 2, "skipped": 1}
        return max(
            (p.overall_status for p in self.providers),
            key=lambda s: order.get(s, 0),
        )
