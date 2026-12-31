"""AI Agent Healthcheck — report exports (console, JSON, CSV).

Reports must not contain credentials. All secret-bearing fields are redacted,
including exact configured credential values (not just regex-matched tokens).
"""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from pathlib import Path
import sys
import unicodedata
from typing import Any

from .result import DiagnosticResult, DiagnosticSummary, ProviderReport
from .security import (
    redact_configured_credentials,
    redact_dict, redact_value, redact_text,
    validate_no_embedded_secrets,
)


def _config_dict(config_redacted: Any) -> dict[str, Any]:
    """Return a plain-dict configuration, redacting exact credentials."""
    if config_redacted is None:
        return {}
    if hasattr(config_redacted, "to_dict"):
        data = config_redacted.to_dict()
    else:
        data = config_redacted
    if not isinstance(data, dict):
        return {}
    data = redact_dict(data)
    # Redact values under credential-looking keys (api_key, secret, token, ...)
    # that regex patterns may miss when applied to a bare value.
    credential_key_markers = ("api_key", "secret", "token", "password", "passwd", "credential")
    for key, value in list(data.items()):
        if isinstance(value, str) and value and any(m in key.lower() for m in credential_key_markers):
            data[key] = "[REDACTED]"
    # Redact exact configured credential values that regex patterns miss.
    api_keys = {
        k: v for k, v in (getattr(config_redacted, "api_keys", lambda: {})() or {}).items() if v
    }
    if api_keys:
        text = redact_configured_credentials(json.dumps(data, ensure_ascii=False), api_keys)
        try:
            return json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return data
    return data


def _serialize_benchmark(b: Any) -> dict[str, Any]:
    """Serialize a benchmark entry, accepting BenchmarkResult or dict."""
    if hasattr(b, "to_dict"):
        return b.to_dict()
    if isinstance(b, dict):
        return dict(b)
    return {"name": str(b), "complete": False, "error": "unserializable benchmark entry"}


def _console_value(value: Any) -> str:
    """Make untrusted values single-line, with no terminal/control sequences."""
    return "".join(c if unicodedata.category(c) not in ("Cc", "Cf", "Cs", "Zl", "Zp")
                   else f"\\u{ord(c):04x}" for c in str(value))


def console_report(summary: DiagnosticSummary, config_redacted: Any) -> str:
    """Build a human-readable console report."""
    lines: list[str] = []
    lines.append("=" * 68)
    lines.append("AI Agent Healthcheck — Diagnostic Summary")
    lines.append("=" * 68)
    lines.append(f"Run at (UTC): {summary.runs_at_utc}")
    lines.append(f"Connectivity mode: {summary.mode}")
    lines.append(f"Overall status: {summary.overall_status.upper()}")
    lines.append(f"Providers: {len(summary.providers)}")
    lines.append("")
    lines.append("Configuration (secrets redacted):")
    cfg_dict = _config_dict(config_redacted)
    if cfg_dict:
        for key, value in sorted(cfg_dict.items()):
            lines.append(f"  {_console_value(key)}: {_console_value(value)}")
    else:
        lines.append("  (no configuration fields)")
    lines.append("")

    for prov in summary.providers:
        lines.append("-" * 68)
        lines.append(f"Provider: {_console_value(prov.provider)}  [{prov.overall_status.upper()}]")
        lines.append(f"Endpoint: {_console_value(prov.endpoint)}")
        lines.append(f"Checks: {len(prov.results)}")
        for r in prov.results:
            lines.append(
                f"  [{r.status.upper():7}] {r.check_name:24} "
                f"http={r.http_status} latency={r.latency_ms}ms "
                f"retry={r.retry_count} cls={r.error_classification}"
            )
            if r.message:
                lines.append(f"        {_console_value(r.message)}")
            if r.retry_after_seconds is not None:
                lines.append(f"        retry_after={r.retry_after_seconds}s")
        lines.append("")

    if summary.gpu:
        lines.append("-" * 68)
        lines.append("GPU Diagnostics:")
        for g in summary.gpu:
            lines.append(
                f"  GPU {g.get('index')}: {_console_value(g.get('name'))} | "
                f"VRAM {g.get('vram_used_mb')}/{g.get('vram_total_mb')} MB "
                f"(free {g.get('vram_free_mb')} MB) | "
                f"Util {g.get('utilization_percent')}% | "
                f"Temp {g.get('temperature_celsius')}C | "
                f"Driver {_console_value(g.get('driver_version'))}"
            )
        lines.append("")

    if summary.benchmarks:
        lines.append("-" * 68)
        lines.append("Benchmarks:")
        for b in summary.benchmarks:
            b = _serialize_benchmark(b)
            lines.append(
                f"  {_console_value(b.get('name'))}: {'ok' if b.get('complete') else 'fail'} "
                f"latency={b.get('latency_ms')}ms"
            )

    lines.append("=" * 68)
    return redact_configured_credentials("\n".join(lines), getattr(config_redacted, "api_keys", lambda: {})())


def _safe_unicode(value):
    if isinstance(value, str):
        return "".join(f"\\u{ord(c):04x}" if 0xD800 <= ord(c) <= 0xDFFF else c for c in value)
    if isinstance(value, dict):
        return {_safe_unicode(k): _safe_unicode(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe_unicode(v) for v in value]
    return value


def json_report(summary: DiagnosticSummary, config_redacted: Any) -> str:
    """Build a JSON report string (secrets redacted)."""
    payload: dict[str, Any] = {
        "diagnostic_summary": summary.to_dict(),
        "configuration": _config_dict(config_redacted),
    }
    return json.dumps(_safe_unicode(redact_value(payload, getattr(config_redacted, "api_keys", lambda: {})())), indent=2, ensure_ascii=False, allow_nan=False)


def csv_report(summary: DiagnosticSummary, config=None) -> str:
    """Build a CSV report of all diagnostic results."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "provider", "endpoint", "check_name", "status",
        "http_status", "latency_ms", "model", "retry_count",
        "retry_after_seconds", "error_classification", "message",
        "timestamp_utc",
    ])
    for prov in summary.providers:
        for r in prov.results:
            row = [
                r.provider, r.endpoint, r.check_name, r.status,
                r.http_status, r.latency_ms, r.model, r.retry_count,
                r.retry_after_seconds, r.error_classification,
                r.message, r.timestamp_utc,
            ]
            row = _safe_unicode(redact_value(row, getattr(config, "api_keys", lambda: {})()))
            writer.writerow([("'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v) for v in row])
    return output.getvalue()


def _atomic_write(path, payload):
    data = payload.encode("utf-8")
    destination = Path(path)
    fd, temporary = tempfile.mkstemp(dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json_file(summary: DiagnosticSummary, config_redacted: Any, path: str) -> None:
    payload = json_report(summary, config_redacted)
    validate_no_embedded_secrets(payload, context="JSON report artifact")
    _atomic_write(path, payload)


def write_csv_file(summary: DiagnosticSummary, path: str, config=None) -> None:
    payload = csv_report(summary, config)
    validate_no_embedded_secrets(payload, context="CSV report artifact")
    _atomic_write(path, payload)


def print_console(summary: DiagnosticSummary, config_redacted: Any, stream: Any = None) -> None:
    stream = sys.stdout if stream is None else stream
    payload = _safe_unicode(console_report(summary, config_redacted))
    if getattr(stream, "encoding", None):
        payload = payload.encode(stream.encoding, errors="backslashreplace").decode(stream.encoding)
    stream.write(payload)
    stream.write("\n")
    stream.flush()
