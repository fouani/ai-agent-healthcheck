# Architecture Overview — AI Agent Healthcheck

## Design goals

- **Portable**: Python 3.11+, standard library only, no third-party dependencies.
- **Read-only diagnostics**: providers are probed, never modified.
- **Secret-safe**: API keys from environment variables only; redacted in logs/exceptions/reports.
- **Offline-first**: default mode is OFFLINE; no network unless explicitly authorized.
- **Bounded retries**: exponential backoff + jitter, Retry-After respected, never indefinite.

## Module map

| Module | Responsibility |
|--------|----------------|
| `result.py` | Shared diagnostic result schema (`DiagnosticResult`, `ProviderReport`, `DiagnosticSummary`) |
| `config.py` | Environment-based configuration, redaction, connectivity mode |
| `security.py` | Secret redaction, embedded-secret detection, endpoint safety |
| `retry.py` | Bounded exponential backoff with jitter, Retry-After, attempt records |
| `connectivity.py` | OFFLINE / LOCAL / ONLINE gate enforcement |
| `providers/base.py` | Base adapter with retry HTTP client (no redirect following), token extraction |
| `providers/nim.py` | NVIDIA NIM adapter |
| `providers/openai_compat.py` | Generic OpenAI-compatible adapter |
| `providers/llamacpp.py` | llama.cpp server adapter |
| `providers/ollama.py` | Ollama adapter |
| `providers/hermes.py` | Optional Hermes Agent read-only probe |
| `providers/openultron.py` | Optional OpenUltron read-only probe |
| `gpu.py` | Read-only NVIDIA GPU inspection via nvidia-smi |
| `benchmarks.py` | Controlled synthetic benchmarks with request budget |
| `reports.py` | Console, JSON, CSV report exports with secret validation |
| `orchestrator.py` | Runs all adapters, GPU, benchmarks; assembles `DiagnosticSummary` |
| `cli.py` | argparse CLI with exit codes reflecting diagnostic status |

## Data flow

1. `HealthcheckConfig.from_env()` loads config from `AAHC_*` environment variables.
2. `ConnectivityGate` decides whether each configured endpoint may be contacted.
3. `orchestrator.run_healthcheck()` instantiates all six adapters and runs each.
4. Each inference adapter calls its provider's documented endpoints; optional health probes require a user-confirmed JSON route. Requests go via `BaseProviderAdapter._fetch_json`,
   which applies retry/backoff, never follows redirects, and redacts secrets.
5. `DiagnosticSummary` aggregates provider reports, GPU data, and benchmarks.
6. `reports.py` renders console/JSON/CSV, validating no embedded secrets before writing.

## Security boundaries

- No credentials in source code.
- `Authorization` headers never printed.
- Redirects not followed (auth headers not re-sent cross-origin).
- TLS validated via `urllib` defaults.
- No network scanning or service discovery.
- Generated model code never executed.
