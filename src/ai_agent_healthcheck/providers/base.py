"""AI Agent Healthcheck — base provider adapter."""

from __future__ import annotations

import json
import http.client
import math
from dataclasses import dataclass
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Optional

from ..config import HealthcheckConfig
from ..connectivity import ConnectivityGate, is_local_address
from ..retry import BackoffScheduler, http_date_to_seconds, RetryPolicy
from ..result import DiagnosticResult, ProviderReport
from ..security import (
    redact_configured_credentials, redact_value,
    redact_dict,
    redact_text,
    default_tls_context, has_embedded_secrets,
)


def _invalid_json_constant(value):
    raise ValueError("nonstandard JSON constant")


def _check_json_depth(value, max_depth=64):
    """Reject excessive nesting, nonfinite floats, and unpaired surrogates."""
    stack = [(value, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            raise ValueError("response nesting limit")
        if isinstance(node, dict):
            stack.extend((item, depth + 1) for item in node.values())
            stack.extend((key, depth + 1) for key in node)
        elif isinstance(node, list):
            stack.extend((item, depth + 1) for item in node)
        elif isinstance(node, float) and not math.isfinite(node):
            raise ValueError("nonfinite number")
        elif isinstance(node, str) and any(0xD800 <= ord(c) <= 0xDFFF for c in node):
            raise ValueError("unpaired Unicode surrogate")



class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Suppress automatic redirect following.

    urllib follows redirects by default and re-sends Authorization headers on
    cross-origin redirects. This handler forces a 3xx response to surface as an
    HTTPError so the caller can inspect it without following.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # do not follow; urllib raises HTTPError with the 3xx response


@dataclass
class RequestBudget:
    remaining: int
    wait_remaining: float

class BaseProviderAdapter(ABC):
    """Abstract base for all provider adapters.

    Adapters perform read-only diagnostics only. They never modify provider
    state, never execute model-generated code, and never upload project data.
    """

    def __init__(self, name: str, config: HealthcheckConfig, gate: ConnectivityGate) -> None:
        self.name = name
        self.config = config
        self.gate = gate
        self.policy = RetryPolicy(
            max_retries=config.max_retries,
            base_backoff_seconds=config.base_backoff_seconds,
            max_backoff_seconds=config.max_backoff_seconds,
        )
        self.scheduler = BackoffScheduler(self.policy)
        # Opener that never follows redirects and validates TLS certificates.
        context = default_tls_context()
        https_handler = urllib.request.HTTPSHandler(context=context)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler, https_handler)
        # HTTP request counter used by benchmarks to enforce the request
        # budget at the transport level (AH-04).
        self._http_requests_used = 0
        self.budget = None
        self.selected_model = None

    @property
    def http_requests_used(self) -> int:
        """Return the number of HTTP requests made by this adapter."""
        return self._http_requests_used

    def reset_http_requests(self) -> None:
        """Reset the HTTP request counter."""
        self._http_requests_used = 0

    @abstractmethod
    def endpoint(self) -> Optional[str]:
        """Return the configured endpoint, or None if not set."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if the provider has a configured endpoint."""

    @abstractmethod
    def run_diagnostics(self) -> ProviderReport:
        """Run all supported diagnostics and return a ProviderReport."""

    # -- URL normalization (AH-01) ---------------------------------------

    def _normalize_endpoint(self, endpoint: str) -> str:
        """Strip trailing slash and normalize a provider base URL.

        Uses urllib.parse so paths are joined correctly and an endpoint ending
        in /v1 never produces /v1/v1/models.
        """
        parsed = urllib.parse.urlparse(endpoint)
        path = parsed.path.rstrip("/") if parsed.path else ""
        return urllib.parse.urlunparse(
            (parsed.scheme, parsed.netloc, path, parsed.params, parsed.query, parsed.fragment)
        )

    def _endpoint_url(self, endpoint: str, path: str) -> str:
        """Join a normalized base endpoint with a path component.

        ``path`` is treated as an absolute path (it always starts with "/") so
        that urljoin replaces the base path entirely: a base ending in /v1
        joined with /v1/models yields ".../v1/models", never ".../v1/v1/models"
        (AH-01).
        """
        base = self._normalize_endpoint(endpoint)
        if base.endswith("/v1"):
            base = base[:-3]
        return base + path

    # -- HTTP transport with retries (AH-04, AH-06, AH-08, AH-10) -------

    def _fetch_json(
        self,
        url: str,
        method: str = "GET",
        headers: Optional[dict[str, str]] = None,
        body: Optional[dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> tuple[Optional[int], Optional[dict[str, Any]], Optional[str], Optional[float], Optional[dict[str, str]]]:
        """Perform an HTTP request with retry/backoff.

        Returns (http_status, json_body, error_message, latency_ms, response_headers).
        On failure, json_body is None and error_message describes the failure.
        All auth headers are redacted before any logging/exception.
        Redirects are not followed, so Authorization headers are never re-sent
        on cross-origin redirects.

        Retry accounting is reset per HTTP request so backoff delays and
        attempt counts are computed per-request (AH-10). Malformed JSON or an
        invalid response schema on a successful HTTP response is treated as a
        diagnostic failure (AH-08): json_body is None and error_message is set.
        """
        self.scheduler.reset()
        if not self.gate.may_contact(url):
            return None, None, "blocked by connectivity policy", None, None
        if urllib.parse.urlsplit(url).scheme == "http" and not (urllib.parse.urlsplit(url).hostname in ("localhost", "127.0.0.1", "::1")) and any(k.lower() == "authorization" for k in (headers or {})):
            return None, None, "authentication requires HTTPS outside loopback", None, None
        if urllib.parse.urlsplit(url).hostname == "localhost" and (self.gate.mode == "LOCAL" or urllib.parse.urlsplit(url).scheme == "http"):
            # Do not rely on DNS or hosts-file resolution in LOCAL mode.
            u = urllib.parse.urlsplit(url)
            url = urllib.parse.urlunsplit((u.scheme, "127.0.0.1" + (f":{u.port}" if u.port else ""), u.path, "", ""))
        if timeout is None:
            timeout = self.config.request_timeout_seconds

        # Per-request retry accounting is available via scheduler.reset()
        # (AH-10). Attempt evidence accumulates across the diagnostic run so
        # retry-exhaustion reporting reflects all attempts made.

        req_headers = dict(headers or {})
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        else:
            data = None

        attempt = 0
        last_status: Optional[int] = None
        last_error: Optional[str] = None
        last_retry_after: Optional[float] = None
        last_headers: Optional[dict[str, str]] = None

        while True:
            if self.budget is not None:
                if self.budget.remaining <= 0:
                    return last_status, None, "benchmark request budget exhausted", None, last_headers
                self.budget.remaining -= 1
            attempt += 1
            # Count each HTTP attempt (including retries) for budget enforcement.
            self._http_requests_used += 1
            start = time.monotonic()
            try:
                req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
                with self._opener.open(req, timeout=timeout) as resp:
                    last_error = None
                    last_status = resp.status
                    last_headers = dict(resp.headers)
                    raw = resp.read(2_000_001)
                    latency_ms = (time.monotonic() - start) * 1000.0
                    try:
                        if len(raw) > 2_000_000:
                            raise ValueError("response size limit")
                        body_json = json.loads(raw.decode("utf-8"), parse_constant=_invalid_json_constant)
                        _check_json_depth(body_json)
                        if not isinstance(body_json, dict):
                            raise ValueError("invalid response schema")
                    except (ValueError, RecursionError):
                        # Malformed JSON on a successful HTTP response = failure.
                        body_json = None
                        last_error = f"malformed JSON response (HTTP {resp.status})"
                    self.scheduler.record_final(last_status, last_error)
                    return last_status, body_json, last_error, latency_ms, last_headers
            except urllib.error.HTTPError as exc:
                latency_ms = (time.monotonic() - start) * 1000.0
                last_status = exc.code
                last_headers = dict(exc.headers) if exc.headers else None
                retry_after = self._parse_retry_after(last_headers)
                last_retry_after = retry_after
                try:
                    body_raw = exc.read(16384).decode("utf-8", errors="replace")
                except (OSError, http.client.HTTPException):
                    body_raw = ""
                finally:
                    exc.close()
                latency_ms = (time.monotonic() - start) * 1000.0
                try:
                    body_json = json.loads(body_raw, parse_constant=_invalid_json_constant) if body_raw else None
                    _check_json_depth(body_json)
                except (ValueError, RecursionError):
                    body_json = None
                redacted_body = redact_configured_credentials(body_raw, self.config.api_keys())
                last_error = f"HTTP {exc.code}" + (": [REDACTED] credential omitted" if "[REDACTED]" in redacted_body else "")
                # Decide whether to retry.
                if not self.scheduler.should_retry_http_status(exc.code):
                    self.scheduler.record_final(exc.code, last_error)
                    return last_status, body_json, last_error, latency_ms, last_headers
                before = len(self.scheduler.attempts)
                delay = self.scheduler.next_delay(exc.code, last_error, retry_after)
                if delay < 0 or not self._may_wait(delay):
                    if len(self.scheduler.attempts) == before:
                        self.scheduler.record_final(exc.code, last_error)
                    else:
                        self.scheduler.attempts[-1].waited_seconds = 0.0
                    return last_status, body_json, last_error, latency_ms, last_headers
                time.sleep(delay)
                continue
            except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as exc:
                latency_ms = None
                import socket, ssl
                reason = getattr(exc, "reason", exc)
                kind = "TLS validation" if isinstance(reason, ssl.SSLError) else "DNS" if isinstance(reason, socket.gaierror) else "timeout" if isinstance(reason, TimeoutError) else "connection"
                last_error = f"network error: {kind}"
                if not self.scheduler.should_retry_http_status(None):
                    self.scheduler.record_final(None, last_error)
                    return None, None, last_error, None, None
                delay = self.scheduler.next_delay(None, last_error, None)
                if delay < 0 or not self._may_wait(delay):
                    if delay < 0:
                        self.scheduler.record_final(None, last_error)
                    else:
                        self.scheduler.attempts[-1].waited_seconds = 0.0
                    return None, None, last_error, None, None
                time.sleep(delay)
                continue

    def _may_wait(self, delay):
        if self.budget is None:
            return True
        if self.budget.remaining <= 0 or delay > self.budget.wait_remaining:
            return False
        self.budget.wait_remaining -= delay
        return True

    @staticmethod
    def _parse_retry_after(headers: Optional[dict[str, str]]) -> Optional[float]:
        """Parse Retry-After supporting numeric seconds and HTTP-date values."""
        if not headers:
            return None
        for key, value in headers.items():
            if key.lower() == "retry-after":
                return http_date_to_seconds(value)
        return None

    @staticmethod
    def _evaluate_completion(resp: Any) -> tuple[bool, Optional[str], dict[str, Any]]:
        """Evaluate a completion response for genuine completeness (AH-09).

        Returns (complete, finish_reason, details).
        A response with finish_reason == "length" (content truncated) is not
        treated as fully complete.
        """
        complete = False
        finish_reason: Optional[str] = None
        details: dict[str, Any] = {}

        if not isinstance(resp, dict):
            return complete, finish_reason, details

        choices = resp.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                finish_reason = first.get("finish_reason")
                if finish_reason is not None:
                    details["finish_reason"] = finish_reason
                # NVIDIA / OpenAI-compatible message content.
                msg = first.get("message")
                if isinstance(msg, dict) and msg.get("content"):
                    complete = True
                elif isinstance(first.get("text"), str) and first.get("text"):
                    complete = True
                elif isinstance(first.get("content"), str) and first.get("content"):
                    complete = True
                # finish_reason == "length" means the response was truncated.
                if finish_reason not in (None, "stop", "eos"):
                    complete = False
                return complete, finish_reason, details

        # Ollama-style generate response.
        if isinstance(resp.get("response"), str) and resp.get("response"):
            complete = True
            finish_reason = resp.get("done_reason")
            if resp.get("done") is False or finish_reason not in (None, "stop", "eos"):
                complete = False
            return complete, finish_reason, details

        # llama.cpp-style completions response.
        if isinstance(resp.get("content"), str) and resp.get("content"):
            complete = True
            finish_reason = resp.get("finish_reason")
            if finish_reason is not None:
                details["finish_reason"] = finish_reason
            if finish_reason == "length":
                complete = False
            return complete, finish_reason, details

        return complete, finish_reason, details

    @staticmethod
    def _extract_token_usage(body: Any) -> Optional[int]:
        """Extract reported token usage from a provider response, if present.

        Never invents token counts; ignores invalid or unsafe integers.
        Counts must be integral and within the interoperable JSON integer range.
        """
        if not isinstance(body, dict):
            return None
        def valid_count(value):
            if type(value) is int:
                return 0 <= value <= 2**53 - 1
            if type(value) is float:
                return math.isfinite(value) and value.is_integer() and 0 <= value <= 2**53 - 1
            return False

        for key in ("usage", "tokens", "token_usage"):
            usage = body.get(key)
            if isinstance(usage, dict):
                for sub in ("total_tokens", "total", "tokens"):
                    if valid_count(usage.get(sub)):
                        return int(usage[sub])
            if valid_count(usage):
                return int(usage)
        return None

    def _redact_details(self, details: Optional[dict[str, Any]]) -> dict[str, Any]:
        """Redact both regex-matched secrets and exact configured credentials."""
        return redact_value(details or {}, self.config.api_keys())

    def _result(
        self,
        check_name: str,
        status: str,
        message: str = "",
        latency_ms: Optional[float] = None,
        http_status: Optional[int] = None,
        model: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
        retry_count: int = 0,
        retry_after_seconds: Optional[float] = None,
        error_classification: Optional[str] = None,
    ) -> DiagnosticResult:
        return DiagnosticResult(
            provider=self.name,
            endpoint=redact_configured_credentials(self.endpoint(), self.config.api_keys()),
            check_name=check_name,
            status=status,
            latency_ms=latency_ms,
            http_status=http_status,
            model=redact_configured_credentials(model, self.config.api_keys()) if model is not None else None,
            message=redact_configured_credentials(message, {k: v for k, v in self.config.api_keys().items() if v}),
            details=self._redact_details(dict(details or {}, **({"attempts": self.scheduler.summary()} if check_name != "connectivity" else {}))),
            retry_count=max(0, len(self.scheduler.attempts)-1) if check_name != "connectivity" else 0,
            retry_after_seconds=retry_after_seconds,
            error_classification=error_classification,
        )

    def _classify_error(self, http_status: Optional[int], error: Optional[str]) -> str:
        if http_status is None:
            return "network"
        if http_status in (401, 403):
            return "auth"
        if http_status == 429:
            return "rate_limit"
        if http_status == 404:
            return "client"
        if 400 <= http_status < 500:
            return "client"
        if 500 <= http_status < 600:
            return "server"
        return "other"


class JsonProviderAdapter(BaseProviderAdapter):
    """Shared diagnostics for documented JSON provider endpoints."""
    config_prefix = ""
    inventory_path = "/v1/models"
    completion_path = "/v1/chat/completions"
    health_path = None
    inventory_field = "data"
    model_field = "id"

    def endpoint(self):
        return getattr(self.config, self.config_prefix + "_endpoint")

    def is_configured(self):
        return bool(self.endpoint())

    def _headers(self):
        key = getattr(self.config, self.config_prefix + "_api_key", None)
        return {"Authorization": "Bearer " + key} if key else {}

    def _extract_models(self, body):
        if not isinstance(body, dict) or not isinstance(body.get(self.inventory_field), list):
            return []
        return [row[self.model_field] for row in body[self.inventory_field]
                if isinstance(row, dict) and isinstance(row.get(self.model_field), str)]

    def _failure(self, check, response):
        status, body, error, latency, headers = response
        if status is None or not 200 <= status < 300:
            cls = self._classify_error(status, error)
            return self._result(check, "warn" if status == 429 else "error" if status is None else "fail",
                                error or "HTTP request failed", latency, status,
                                retry_after_seconds=self._parse_retry_after(headers), error_classification=cls)
        if not isinstance(body, dict):
            return self._result(check, "fail", error or "Malformed JSON response", latency, status,
                                error_classification="malformed")
        return None

    def run_diagnostics(self):
        report = ProviderReport(self.name, redact_configured_credentials(self.endpoint(), self.config.api_keys()))
        ep = self.endpoint()
        if not ep or not self.gate.may_contact(ep):
            report.add(self._result("connectivity", "skipped", "Endpoint not configured or blocked by connectivity mode."))
            return report
        if self.health_path:
            response = self._fetch_json(self._endpoint_url(ep, self.health_path), headers=self._headers())
            failed = self._failure("health", response)
            report.add(failed or self._result("health", "ok", "Health endpoint reachable.",
                       response[3], response[0], details={"observed": True}))
            if failed and failed.http_status in (401, 403, 429):
                return report
        if not self.inventory_path:
            return report
        response = self._fetch_json(self._endpoint_url(ep, self.inventory_path), headers=self._headers())
        failed = self._failure("model_inventory", response)
        models = []
        if failed:
            report.add(failed)
            if failed.http_status in (401, 403, 429) or failed.http_status is None:
                return report
        elif not isinstance(response[1].get(self.inventory_field), list):
            report.add(self._result("model_inventory", "fail", "Invalid model inventory schema.",
                       response[3], response[0], error_classification="malformed"))
        else:
            models = self._extract_models(response[1])
            report.add(self._result("model_inventory", "ok",
                       f"Retrieved {len(models)} model(s).", response[3], response[0],
                       model=models[0] if models else None, details={"models": models, "observed": True}))
        configured = getattr(self.config, self.config_prefix + "_model")
        self.selected_model = models[0] if configured == "healthcheck" and models else configured
        result, _ = self.probe_completion(self.config.synthetic_prompt, 64)
        report.add(result)
        return report

    def probe_completion(self, prompt, max_tokens=64):
        model = self.selected_model or getattr(self.config, self.config_prefix + "_model")
        if has_embedded_secrets(model) or any(key and key in model for key in self.config.api_keys().values()):
            self.scheduler.reset()
            return self._result("completion", "fail", "Model identifier rejected: potential credential.",
                                error_classification="client"), ""
        if self.completion_path == "/api/generate":
            payload = {"model": model, "prompt": prompt, "stream": False,
                       "options": {"num_predict": max_tokens, "temperature": 0}}
        elif self.completion_path == "/v1/completions":
            payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
        else:
            payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0, "stream": False}
        response = self._fetch_json(self._endpoint_url(self.endpoint(), self.completion_path),
                                    method="POST", headers=self._headers(), body=payload)
        failed = self._failure("completion", response)
        if failed:
            failed.model = redact_configured_credentials(model, self.config.api_keys())
            return failed, ""
        status, body, _, latency, _ = response
        complete, reason, details = self._evaluate_completion(body)
        content = body.get("response", body.get("content", ""))
        if isinstance(body.get("choices"), list) and body["choices"] and isinstance(body["choices"][0], dict):
            choice = body["choices"][0]
            msg = choice.get("message")
            content = msg.get("content", "") if isinstance(msg, dict) else choice.get("text", choice.get("content", ""))
        content = content if isinstance(content, str) else ""
        complete = complete and bool(content.strip())
        tokens = self._extract_token_usage(body)
        if tokens is not None:
            details["reported_total_tokens"] = tokens
        if reason is not None and not isinstance(reason, str):
            complete, reason = False, "invalid"
        details.update({"content_length": len(content), "observed": True, "finish_reason": reason})
        return self._result("completion", "ok" if complete else "warn",
                            "Completion returned usable text." if complete else f"Incomplete response (finish_reason={reason}).",
                            latency, status, model=model, details=details), content
