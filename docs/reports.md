# Report Formats — AI Agent Healthcheck

## Console report

Human-readable output showing run timestamp, connectivity mode, overall status,
per-provider results (status, HTTP status, latency, retry count, error
classification, message), GPU diagnostics, and benchmarks.

## JSON report

Top-level structure:

```json
{
  "diagnostic_summary": {
    "runs_at_utc": "2026-12-31T12:00:00+00:00",
    "mode": "OFFLINE",
    "provider_count": 6,
    "overall_status": "skipped",
    "providers": [ ... ],
    "gpu": [ ... ],
    "benchmarks": [ ... ]
  },
  "configuration": { ... redacted ... }
}
```

Each diagnostic result carries: `provider`, `endpoint`, `check_name`, `status`,
`latency_ms`, `http_status`, `model`, `message`, `details`, `timestamp_utc`,
`retry_count`, `retry_after_seconds`, `error_classification`.

`error_classification` values: `auth`, `network`, `rate_limit`, `server`,
`client`, `malformed`, `other`, `none`.

## CSV report

Flat table with one row per diagnostic result:

`provider,endpoint,check_name,status,http_status,latency_ms,model,retry_count,retry_after_seconds,error_classification,message,timestamp_utc`

## Secret safety

All report writers validate that no embedded credentials are present before
writing. API keys are redacted in `configuration` blocks. `Authorization`
headers are never included.
