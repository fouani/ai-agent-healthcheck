"""AI Agent Healthcheck — configuration management.

Reads configuration from environment variables and an optional config file.
Never embeds real credentials.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

from .security import is_safe_endpoint, validate_endpoint_structure, redact_value, has_embedded_secrets
import math
from dataclasses import asdict

CONNECTIVITY_OFFLINE = "OFFLINE"
CONNECTIVITY_LOCAL = "LOCAL"
CONNECTIVITY_ONLINE = "ONLINE"

# Default model name used when no provider-specific model is configured.
DEFAULT_MODEL = "healthcheck"


@dataclass
class HealthcheckConfig:
    mode: str = CONNECTIVITY_OFFLINE
    nvidia_nim_endpoint: Optional[str] = None
    nvidia_nim_api_key: Optional[str] = field(default=None, repr=False)
    nvidia_nim_model: str = DEFAULT_MODEL
    openai_compat_endpoint: Optional[str] = None
    openai_compat_api_key: Optional[str] = field(default=None, repr=False)
    openai_compat_model: str = DEFAULT_MODEL
    llamacpp_endpoint: Optional[str] = None
    llamacpp_model: str = DEFAULT_MODEL
    ollama_endpoint: Optional[str] = None
    ollama_model: str = DEFAULT_MODEL
    hermes_endpoint: Optional[str] = None
    hermes_model: str = DEFAULT_MODEL
    openultron_endpoint: Optional[str] = None
    openultron_model: str = DEFAULT_MODEL
    request_timeout_seconds: float = 30.0
    max_retries: int = 3
    base_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 30.0
    enable_gpu: bool = True
    enable_benchmarks: bool = False
    benchmark_request_budget: int = 5
    benchmark_wait_budget_seconds: float = 300.0
    synthetic_prompt: str = "Healthcheck synthetic diagnostic probe."

    @classmethod
    def from_env(cls) -> "HealthcheckConfig":
        def env(name: str, default: Optional[str] = None) -> Optional[str]:
            return os.environ.get(name, default)

        def env_float(name: str, default: float) -> float:
            try:
                return float(env(name) or default)
            except (TypeError, ValueError):
                return default

        def env_int(name: str, default: int) -> int:
            try:
                return int(env(name) or default)
            except (TypeError, ValueError):
                return default

        instance = cls(
            mode=env("AAHC_CONNECTIVITY_MODE", CONNECTIVITY_OFFLINE).upper(),
            nvidia_nim_endpoint=env("AAHC_NVIDIA_NIM_ENDPOINT"),
            nvidia_nim_api_key=env("AAHC_NVIDIA_NIM_API_KEY"),
            nvidia_nim_model=env("AAHC_NVIDIA_NIM_MODEL", DEFAULT_MODEL),
            openai_compat_endpoint=env("AAHC_OPENAI_COMPAT_ENDPOINT"),
            openai_compat_api_key=env("AAHC_OPENAI_COMPAT_API_KEY"),
            openai_compat_model=env("AAHC_OPENAI_COMPAT_MODEL", DEFAULT_MODEL),
            llamacpp_endpoint=env("AAHC_LLAMACPP_ENDPOINT"),
            llamacpp_model=env("AAHC_LLAMACPP_MODEL", DEFAULT_MODEL),
            ollama_endpoint=env("AAHC_OLLAMA_ENDPOINT"),
            ollama_model=env("AAHC_OLLAMA_MODEL", DEFAULT_MODEL),
            hermes_endpoint=env("AAHC_HERMES_ENDPOINT"),
            hermes_model=env("AAHC_HERMES_MODEL", DEFAULT_MODEL),
            openultron_endpoint=env("AAHC_OPENULTRON_ENDPOINT"),
            openultron_model=env("AAHC_OPENULTRON_MODEL", DEFAULT_MODEL),
            request_timeout_seconds=env_float("AAHC_REQUEST_TIMEOUT_SECONDS", 30.0),
            max_retries=env_int("AAHC_MAX_RETRIES", 3),
            base_backoff_seconds=env_float("AAHC_BASE_BACKOFF_SECONDS", 1.0),
            max_backoff_seconds=env_float("AAHC_MAX_BACKOFF_SECONDS", 30.0),
            enable_gpu=env("AAHC_ENABLE_GPU", "1") not in ("0", "false", "False"),
            enable_benchmarks=env("AAHC_ENABLE_BENCHMARKS", "0") in ("1", "true", "True"),
            benchmark_request_budget=env_int("AAHC_BENCHMARK_REQUEST_BUDGET", 5),
            benchmark_wait_budget_seconds=env_float("AAHC_BENCHMARK_WAIT_BUDGET_SECONDS", 300.0),
            synthetic_prompt=env("AAHC_SYNTHETIC_PROMPT", "Healthcheck synthetic diagnostic probe."),
        )

        cls._validate_endpoints(
            nvidia_nim_endpoint=env("AAHC_NVIDIA_NIM_ENDPOINT"),
            openai_compat_endpoint=env("AAHC_OPENAI_COMPAT_ENDPOINT"),
            llamacpp_endpoint=env("AAHC_LLAMACPP_ENDPOINT"),
            ollama_endpoint=env("AAHC_OLLAMA_ENDPOINT"),
            hermes_endpoint=env("AAHC_HERMES_ENDPOINT"),
            openultron_endpoint=env("AAHC_OPENULTRON_ENDPOINT"),
        )
        instance.validate()
        return instance

    @classmethod
    def _validate_endpoints(cls, **endpoints: Optional[str]) -> None:
        """Reject endpoints with unsupported schemes or embedded credentials."""
        for name, url in endpoints.items():
            if url:
                validate_endpoint_structure(url)
                if not is_safe_endpoint(url):
                    raise ValueError(
                        f"Unsafe endpoint for {name}: credentials must not be embedded in the URL. "
                        "Use the corresponding AAHC_*_API_KEY environment variable instead."
                    )

    def validate(self):
        self._validate_endpoints(**self.configured_endpoints())
        if self.mode not in ("OFFLINE", "LOCAL", "ONLINE"):
            raise ValueError("Invalid connectivity mode.")
        for value in (self.request_timeout_seconds, self.base_backoff_seconds,
                      self.max_backoff_seconds, self.benchmark_wait_budget_seconds):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Timeout and wait settings must be finite and nonnegative.")
        if self.request_timeout_seconds <= 0 or not 0 <= self.max_retries <= 20 or self.benchmark_request_budget < 0:
            raise ValueError("Invalid timeout, retry count or request budget.")
        if has_embedded_secrets(self.synthetic_prompt) or any(key and key in self.synthetic_prompt for key in self.api_keys().values()):
            raise ValueError("Credentials must not appear in diagnostic prompts.")
        for endpoint in self.configured_endpoints().values():
            if has_embedded_secrets(endpoint) or any(key and key in endpoint for key in self.api_keys().values()):
                raise ValueError("Credentials must not appear in endpoints.")

    def is_online(self) -> bool:
        return self.mode == CONNECTIVITY_ONLINE

    def is_local(self) -> bool:
        return self.mode == CONNECTIVITY_LOCAL

    def is_offline(self) -> bool:
        return self.mode == CONNECTIVITY_OFFLINE

    def configured_endpoints(self) -> dict[str, str]:
        """Return all provider-name -> endpoint mappings that are configured."""
        endpoints: dict[str, str] = {}
        if self.nvidia_nim_endpoint:
            endpoints["nvidia_nim"] = self.nvidia_nim_endpoint
        if self.openai_compat_endpoint:
            endpoints["openai_compat"] = self.openai_compat_endpoint
        if self.llamacpp_endpoint:
            endpoints["llamacpp"] = self.llamacpp_endpoint
        if self.ollama_endpoint:
            endpoints["ollama"] = self.ollama_endpoint
        if self.hermes_endpoint:
            endpoints["hermes"] = self.hermes_endpoint
        if self.openultron_endpoint:
            endpoints["openultron"] = self.openultron_endpoint
        return endpoints

    def api_keys(self) -> dict[str, Optional[str]]:
        """Return the configured API key values for redaction purposes."""
        return {
            "nvidia_nim_api_key": self.nvidia_nim_api_key,
            "openai_compat_api_key": self.openai_compat_api_key,
        }

    def redacted_copy(self) -> "HealthcheckConfig":
        """Return a copy with all secret fields redacted for logs/reports."""
        values = {name: redact_value(value, self.api_keys()) for name, value in asdict(self).items()}
        for name, value in self.api_keys().items():
            values[name] = "[REDACTED]" if value else None
        return HealthcheckConfig(**values)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation of the configuration (secrets redacted)."""
        from dataclasses import asdict

        return asdict(self.redacted_copy())
