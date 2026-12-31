# Validation and limitations

The version 0.1.0 runtime source and test suite were validated using disposable
loopback HTTP fixtures. The regression runner denies external socket and DNS
access. Windows Python 3.13.5 and Linux Python 3.12.16 each passed 134 tests.
A separate AI-assisted source review verified targeted credential-redaction,
response-validation, report-export and optional GPU-process fixes. This is
not an external professional security certification.

- Actual live inference endpoints and physical GPUs were not exercised by
  the offline acceptance tests.
- Hermes Agent and OpenUltron are optional JSON health probes, not inference
  adapters. Confirm the route against your own service. OpenUltron live
  compatibility is explicitly unverified.
- A skipped check is not proof of service health.
- Credential recognition cannot guarantee detection of arbitrary or encoded
  secrets. Do not share private reports.
- GPU utility selection trusts the local OS search path. GPU testing used
  mocks rather than hardware.
- Report replacement is atomic per file, not a multi-file transaction or a
  power-loss durability guarantee.
- GitHub CI is configured; its hosted results are not claimed before it runs.

Run from the repository root: `python tools/run_offline_tests.py`.

## v0.1.1 Windows GPU correction

Live testing confirmed detection of two NVIDIA RTX 3070 GPUs
after allowing PROGRAMFILES in the restricted subprocess
environment. GPU-disabled mode and 134 offline tests passed.
Other physical GPUs and live inference providers remain
unverified by this test.
