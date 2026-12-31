# CLI reference

Run from the extracted root with PYTHONPATH set to src (see README).
`python -m ai_agent_healthcheck.cli --help` lists supported flags.

| Option | Purpose |
|---|---|
| --mode OFFLINE/LOCAL/ONLINE | Explicit connectivity mode; default OFFLINE |
| --json PATH | JSON report (create destination directory first) |
| --csv PATH | CSV diagnostic rows |
| --quiet | Suppress console output |
| --enable-gpu | Read-only NVIDIA GPU query |
| --enable-benchmarks | Additional generation probes, ONLINE only |
| --max-retries N | Additional retries per HTTP request, 0–20 |

Environment: AAHC_CONNECTIVITY_MODE, AAHC_ENABLE_GPU (default 1),
AAHC_REQUEST_TIMEOUT_SECONDS (30), AAHC_MAX_RETRIES (3),
AAHC_BASE_BACKOFF_SECONDS (1), AAHC_MAX_BACKOFF_SECONDS (30),
AAHC_ENABLE_BENCHMARKS (0), AAHC_BENCHMARK_REQUEST_BUDGET (5),
AAHC_BENCHMARK_WAIT_BUDGET_SECONDS (300), AAHC_SYNTHETIC_PROMPT (synthetic text only).
See providers.md for provider-specific settings. Benchmark limits apply across
providers and to retries, separately from the ordinary diagnostics; no new
benchmark starts after that provider has failed authentication or rate limits.

Exit codes: 0 = successful/skipped checks; 1 = diagnostic/benchmark warnings
or failures; 2 = invalid configuration, arguments or report-write failure.
A skipped check is not a successful provider verification.
