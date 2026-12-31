# Security Policy

## Supported versions

| Version | Supported |
|---------|-----------|
| 0.1.1 | Yes |
| 0.1.0 | Yes |

## Security principles

- API keys are read only from environment variables (`AAHC_*_API_KEY`).
- Real keys are never embedded in source code.
- Authorization headers are never printed.
- Recognized credential patterns and configured key values are redacted; arbitrary or encoded secrets may evade detection. Keep diagnostic reports private.
- TLS certificates are validated.
- Cross-origin redirects with authentication headers are not automatically followed.
- The toolkit does not scan networks or discover unrelated services.
- AI-generated code is never executed.
- Do not include credentials, databases, private configuration, or sensitive reports in release artifacts.

## Reporting a vulnerability

Use the GitHub repository private vulnerability reporting feature if enabled,
or contact the maintainer privately. Do not include live credentials or
sensitive diagnostic reports. Do not disclose potential vulnerabilities
in public issues or pull requests.

## Credentials in this repository

No real credentials are stored in this repository. If you accidentally commit
a credential, rotate it immediately and notify the owner.
