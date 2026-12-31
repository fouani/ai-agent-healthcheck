# Contributing to AI Agent Healthcheck

Thank you for your interest. This project is maintained by the owner (Oussama Fouani)
and welcomes useful, tested contributions.

## How to contribute

1. Fork the repository.
2. Create a feature branch from `main`.
3. Make your change, with tests.
4. Run the full test suite offline: `python tools/run_offline_tests.py`
5. Submit a pull request.

## Development principles

- Python 3.11+, standard library preferred
- Any new dependency must be justified, version-constrained, and documented
- All provider adapters are read-only diagnostics — never modify provider state
- Never embed credentials in source code
- All secrets must be redacted in logs, exceptions, and reports
- Default tests run without API keys, internet, live models, or GPUs
- Use disposable local HTTP mock servers and synthetic data
- Windows and Linux compatibility required

## Code style

- Follow PEP 8 where practical
- Type hints on public functions
- Docstrings for modules and public classes
- Tests for every new feature and every bug fix

## Security

See SECURITY.md. Report security concerns to the project owner directly —
do not open public issues for potential vulnerabilities.

