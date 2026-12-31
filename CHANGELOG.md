# Changelog

## 0.1.1 - Windows GPU compatibility fix

- Restore NVIDIA GPU detection on affected Windows systems.
- Preserve the restricted subprocess environment.
- Regression coverage for PROGRAMFILES and credential isolation.
- Fixes GitHub issue #3.

## 0.1.0 — Initial release

- Portable Python 3.11+ diagnostic CLI with no third-party runtime dependencies.
- NVIDIA NIM, OpenAI-compatible, llama.cpp and Ollama inference diagnostics; optional user-confirmed Hermes Agent and OpenUltron health probes.
- Offline-first connectivity modes, bounded retries, HTTP status classification, model inventory, synthetic completion checks and optional benchmarks.
- Read-only NVIDIA GPU diagnostics through nvidia-smi.
- Console, JSON and CSV reports, credential redaction and atomic report export.
- Hardened input validation for oversized, malformed, deeply nested and invalid-Unicode responses and token counts.
- Offline mock-server regression suite and Windows/Linux CI configuration.
- English and Arabic documentation, contribution guide, security policy and MIT license.

See [validation and limitations](docs/validation.md). Live OpenUltron compatibility remains unverified.
