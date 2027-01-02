# AI Agent Healthcheck

Portable Python 3.11+ diagnostics for local and cloud AI inference. Version
0.1.1, licensed under MIT. [العربية](README.ar.md)

## Start without installation (Windows PowerShell)

Open PowerShell in the extracted folder:

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:AAHC_ENABLE_GPU = "0"
python -m ai_agent_healthcheck.cli --mode OFFLINE
python tools/run_offline_tests.py
```

Linux: use `export PYTHONPATH="$PWD/src" AAHC_ENABLE_GPU=0` and the same Python
commands. No runtime third-party dependencies. Optional package install:
`python -m pip install -e .` (may download build tooling).

## What the offline run shows

With no provider settings and GPU inspection disabled, the v0.1.1 CLI reports:

```text
Connectivity mode: OFFLINE
Overall status: SKIPPED
Providers: 6
```

All six provider connectivity checks are `SKIPPED`: no endpoint is configured,
and OFFLINE blocks HTTP requests even if one is configured. Exit code `0` means
there were no warnings or failures; it does **not** mean any provider was
verified. Exit code `1` means a diagnostic or benchmark warned or failed;
`2` means invalid configuration/arguments or a report-write failure.

To try both report formats without contacting any provider, keep the environment
above, with no provider endpoints or keys configured. Create the destination
folder first. In PowerShell:

```powershell
New-Item -ItemType Directory -Force reports | Out-Null
python -m ai_agent_healthcheck.cli --mode OFFLINE --json reports/offline.json --csv reports/offline.csv
$LASTEXITCODE
```

In a Linux shell:

```sh
mkdir -p reports
python -m ai_agent_healthcheck.cli --mode OFFLINE --json reports/offline.json --csv reports/offline.csv
echo $?
```

Expect exit code `0`. In JSON, `diagnostic_summary.overall_status` is `skipped`,
`diagnostic_summary.provider_count` is `6`, and each entry in
`diagnostic_summary.providers` has one skipped connectivity check in `results`. The CSV has six data rows (plus its header), all with
`status` set to `skipped`. Keep reports private even when keys are redacted.
See the bundled [JSON example](examples/example_report.json),
[CSV example](examples/example_report.csv) and [report formats](docs/reports.md).

The offline example and both report formats were verified on Debian Linux 13
with Python 3.12.16 and 3.13.5 at v0.1.1; no live providers or GPU were used.

## Use NVIDIA NIM (explicit online request)

In a fresh PowerShell terminal in the extracted directory:

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:AAHC_NVIDIA_NIM_ENDPOINT = "https://integrate.api.nvidia.com/v1"
$env:AAHC_NVIDIA_NIM_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
$secret = Read-Host "NVIDIA API key" -AsSecureString
$env:AAHC_NVIDIA_NIM_API_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
New-Item -ItemType Directory -Force reports | Out-Null
try {
    python -m ai_agent_healthcheck.cli --mode ONLINE --max-retries 1 --json reports/nim.json --csv reports/nim.csv
} finally {
    Remove-Item Env:AAHC_NVIDIA_NIM_API_KEY -ErrorAction SilentlyContinue
    Remove-Variable secret -ErrorAction SilentlyContinue
}
```

This contacts configured endpoints and can consume provider quota. Use a fresh
shell with no other configured endpoints; check the model ID against your
provider inventory. Never use private material as a diagnostic prompt.
A 429 indicates rate limiting, **not proof of a daily limit**; Retry-After
is shown when available. A long requested wait stops retries.

## Local inference and GPU

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:AAHC_LLAMACPP_ENDPOINT = "http://127.0.0.1:8080"
$env:AAHC_ENABLE_GPU = "1"
python -m ai_agent_healthcheck.cli --mode LOCAL
```

Adjust the example endpoint to your own confirmed service address. Use only endpoints you own or are authorized to test. LOCAL accepts explicitly
configured numeric loopback, RFC1918, IPv6 ULA or localhost (IPv4 loopback).
It does not contact public hosts, follow redirects, use environment proxies,
or fall back to cloud. OFFLINE is the default and blocks all HTTP requests.
GPU inspection uses read-only nvidia-smi. The ordinary completion probes
may load a model or consume compute; they do not change configuration.

## Features

- NVIDIA NIM, OpenAI-compatible, llama.cpp and Ollama model/completion probes;
  optional Hermes/OpenUltron JSON health endpoint reachability.
- HTTP status, authentication, connection/DNS/timeout/TLS failures, retries,
  latency, completion and available token usage, GPU VRAM/utilization.
- Optional five distinct synthetic benchmarks with shared request and retry
  wait budgets, including all HTTP attempts. Generated code is never executed.
- Console, JSON and CSV outputs. Keys are redacted; keep diagnostic reports
  private anyway. No keys or personal records should be in published files.

See [CLI](docs/cli.md), [providers](docs/providers.md),
[reports](docs/reports.md), [validation](docs/validation.md) and [license](LICENSE).

Hermes Agent and OpenUltron are optional, user-confirmed JSON health probes, not full inference adapters. OpenUltron live compatibility has not been verified. Offline mock tests do not guarantee compatibility with specific deployed provider versions. No network request is made in OFFLINE mode; set AAHC_ENABLE_GPU=0 to disable local GPU inspection as well.
