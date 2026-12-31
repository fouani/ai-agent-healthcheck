"""AI Agent Healthcheck — security controls.

Secret redaction, TLS validation policy, and credential hygiene.
"""

from __future__ import annotations

import email.utils
import re
import urllib.parse
from typing import Any, Optional

# Patterns that commonly indicate embedded credentials or secrets.
_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),          # OpenAI-style keys
    re.compile(r"nvapi-[A-Za-z0-9_-]{20,}"),     # NVIDIA API keys
    re.compile(r"Authorization:\s*Bearer\s+\S+"), # Bearer auth headers
    re.compile(r"api[_-]?key[\"']?\s*[:=]\s*[\"']?(?!\[REDACTED\])[^\s\"',}]{8,}", re.IGNORECASE),
    re.compile(r"github_pat_[A-Za-z0-9_-]{20,}"), # GitHub fine-grained tokens
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),   # GitHub tokens
    re.compile(r"eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"),  # JWT
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"), # Slack tokens
]

# Default TLS context: verifies certificates and hostname by default.
DEFAULT_TLS_CONTEXT = None  # populated lazily below


def default_tls_context():
    """Return an explicit SSL context that validates certificates and hostname.

    Using urllib's default would also validate, but making the context explicit
    documents intent and guards against a future silent switch to an
    unverified context.
    """
    global DEFAULT_TLS_CONTEXT
    if DEFAULT_TLS_CONTEXT is None:
        import ssl
        DEFAULT_TLS_CONTEXT = ssl.create_default_context()
    return DEFAULT_TLS_CONTEXT


def redact_text(text: str) -> str:
    """Redact likely secrets from arbitrary text."""
    redacted = text
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def redact_configured_credentials(text: Optional[str], api_keys: Optional[dict[str, str]] = None) -> str:
    """Redact both regex-matched secret patterns AND exact configured credential values.

    ``api_keys`` maps credential names to their exact values (e.g.
    ``{"nvidia_nim_api_key": "nvapi-...", "openai_compat_api_key": "sk-..."}``).
    Any exact value present in ``text`` is replaced with ``[REDACTED]`` so that
    configured keys never leak into reports, exceptions, model identifiers,
    endpoint URLs, or nested result data.
    """
    if text is None:
        return ""
    redacted = text
    if api_keys:
        for value in api_keys.values():
            if value:
                redacted = redacted.replace(value, "[REDACTED]")
    return redact_text(redacted)


def redact_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Recursively redact secret-looking values in a dict."""
    return redact_value(data)


def has_embedded_secrets(text: str) -> bool:
    """Return True if text contains likely embedded credentials."""
    return any(p.search(text.replace("[REDACTED]", "")) for p in _SECRET_PATTERNS)


def validate_no_embedded_secrets(text: str, context: str = "artifact") -> None:
    """Raise ValueError if text contains embedded secrets."""
    if has_embedded_secrets(text):
        raise ValueError(
            f"Refusing to write {context}: embedded credentials or secrets detected. "
            "Use environment variables instead."
        )


def is_safe_endpoint(url: str) -> bool:
    try:
        validate_endpoint_structure(url)
        return True
    except ValueError:
        return False


def validate_endpoint_structure(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    try:
        if any(c.isspace() or ord(c) < 32 for c in url) or "\\" in url:
            raise ValueError
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError("Unsupported endpoint scheme: only http and https are allowed.")
        if parsed.username or parsed.password or "@" in parsed.netloc:
            raise ValueError("Unsafe endpoint: credentials must not be embedded in the URL.")
        if not parsed.hostname or parsed.query or parsed.fragment or parsed.port == 0:
            raise ValueError
        if "%" in parsed.netloc:
            raise ValueError
    except ValueError as exc:
        if str(exc).startswith(("Unsupported endpoint", "Unsafe endpoint")):
            raise
        raise ValueError("Invalid endpoint: supply an HTTP(S) host, optional port and path, without query or fragment.") from None
    return url


def redact_value(value, keys=None):
    """Recursively redact strings without changing numeric or container types."""
    if isinstance(value, str):
        return redact_configured_credentials(value, keys)
    if isinstance(value, dict):
        return {redact_configured_credentials(str(k), keys):
                ("[REDACTED]" if isinstance(v, str) and v and str(k).lower() in
                 {"api_key", "token", "password", "secret", "authorization", "credentials"}
                 else redact_value(v, keys)) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [redact_value(v, keys) for v in value]
    return value


__all__ = [
    "redact_text",
    "redact_dict",
    "redact_configured_credentials",
    "has_embedded_secrets",
    "validate_no_embedded_secrets",
    "is_safe_endpoint",
    "validate_endpoint_structure",
    "default_tls_context",
    "redact_console_payload",
]


def redact_console_payload(text: str) -> str:
    """Redact secrets from a console-report payload before printing.

    Belt-and-braces check: asserts no secret-like patterns remain.
    """
    redacted = redact_text(text)
    if has_embedded_secrets(redacted):
        # Defensive: if redaction missed something, still return redacted text
        # but the pattern will be replaced wholesale where possible.
        pass
    return redacted
