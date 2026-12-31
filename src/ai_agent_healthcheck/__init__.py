"""AI Agent Healthcheck — main package."""

from .result import DiagnosticResult, DiagnosticSummary, ProviderReport
from .config import HealthcheckConfig
from .retry import BackoffScheduler, RetryPolicy
from .security import redact_text, redact_dict, redact_configured_credentials, validate_endpoint_structure

__version__ = "0.1.1"

__all__ = [
    "DiagnosticResult",
    "DiagnosticSummary",
    "ProviderReport",
    "HealthcheckConfig",
    "BackoffScheduler",
    "RetryPolicy",
    "redact_text",
    "redact_dict",
    "redact_configured_credentials",
    "validate_endpoint_structure",
    "__version__",
]
