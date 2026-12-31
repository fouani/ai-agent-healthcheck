# Provider Adapters — AI Agent Healthcheck

All adapters are read-only diagnostics. Users must explicitly configure each
endpoint via environment variables; no endpoints are hardcoded.

## Configuration environment variables

| Provider | Endpoint var | API key var |
|----------|-------------|-------------|
| NVIDIA NIM | `AAHC_NVIDIA_NIM_ENDPOINT` | `AAHC_NVIDIA_NIM_API_KEY` |
| OpenAI-compatible | `AAHC_OPENAI_COMPAT_ENDPOINT` | `AAHC_OPENAI_COMPAT_API_KEY` |
| llama.cpp server | `AAHC_LLAMACPP_ENDPOINT` | (none) |
| Ollama | `AAHC_OLLAMA_ENDPOINT` | (none) |
| Hermes Agent | `AAHC_HERMES_ENDPOINT` | (none) |
| OpenUltron | `AAHC_OPENULTRON_ENDPOINT` | (none) |

## NVIDIA NIM

Contract (public, documented NIM API):

- `GET {endpoint}/v1/models` — model inventory
- `POST {endpoint}/v1/chat/completions` — synthetic completion probe

Auth: `Authorization: Bearer <AAHC_NVIDIA_NIM_API_KEY>`

## Generic OpenAI-compatible

Contract (OpenAI-compatible):

- `GET {endpoint}/v1/models` — model inventory
- `POST {endpoint}/v1/chat/completions` — synthetic completion probe

Auth: `Authorization: Bearer <AAHC_OPENAI_COMPAT_API_KEY>`

## llama.cpp server

Contract (llama.cpp server):

- `GET {endpoint}/health` — health probe
- `GET {endpoint}/v1/models` — model inventory
- `POST {endpoint}/v1/completions` — synthetic completion probe

## Ollama

Contract (Ollama API):

- `GET {endpoint}/api/tags` — model inventory
- `POST {endpoint}/api/generate` — synthetic generation probe

## Optional probes

- Hermes Agent: `GET {endpoint}/health` — read-only reachability probe
- OpenUltron: `GET {endpoint}/health` — read-only reachability probe

## Token usage

Where a provider reports usage in its response (e.g. `usage.total_tokens`),
the value is captured in `DiagnosticResult.details.reported_total_tokens`.
Token counts are never invented.

## Model configuration and verified contract references

Use AAHC_NVIDIA_NIM_MODEL, AAHC_OPENAI_COMPAT_MODEL, AAHC_LLAMACPP_MODEL
or AAHC_OLLAMA_MODEL to select a specific model. When the default healthcheck
sentinel is used, the first available inventory model is selected; if no model
is listed, configure the model explicitly for a meaningful probe. A base URL
ending in /v1 is normalized without discarding reverse-proxy prefixes.

- NVIDIA: https://docs.api.nvidia.com/nim/reference/llm-apis
- llama.cpp: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- Ollama: https://docs.ollama.com/api/generate and https://docs.ollama.com/api/tags

Hermes and OpenUltron probes assume a user-confirmed JSON /health route;
contract varies by version and live services were not tested. OpenUltron live compatibility is explicitly unverified. Use only a
base URL whose /health route you have confirmed. Generic OpenAI-compatible
implementations can differ; individual live interoperability is not asserted.
