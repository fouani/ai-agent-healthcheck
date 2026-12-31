"""AI Agent Healthcheck — command-line interface."""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from .config import HealthcheckConfig
from .orchestrator import run_healthcheck
from .reports import (
    console_report,
    csv_report,
    json_report,
    print_console,
    write_csv_file,
    write_json_file,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-agent-healthcheck",
        description="Diagnostic toolkit for cloud and local AI inference providers.",
    )
    parser.add_argument(
        "--mode", choices=["OFFLINE", "LOCAL", "ONLINE"], default=None,
        help="Connectivity mode (default: OFFLINE; overrides AAHC_CONNECTIVITY_MODE).",
    )
    parser.add_argument(
        "--json", metavar="PATH", help="Write JSON report to PATH.",
    )
    parser.add_argument(
        "--csv", metavar="PATH", help="Write CSV report to PATH.",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress console output.",
    )
    parser.add_argument(
        "--enable-gpu", action="store_true", help="Enable NVIDIA GPU inspection.",
    )
    parser.add_argument(
        "--enable-benchmarks", action="store_true",
        help="Enable synthetic benchmarks (requires --mode ONLINE).",
    )
    parser.add_argument(
        "--max-retries", type=int, default=None,
        help="Maximum retry attempts per request.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = HealthcheckConfig.from_env()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    if args.mode is not None:
        config.mode = args.mode
    if args.enable_gpu:
        config.enable_gpu = True
    if args.enable_benchmarks:
        config.enable_benchmarks = True
        if config.mode != "ONLINE":
            print("WARNING: benchmarks require --mode ONLINE; no cloud benchmarks will run.",
                  file=sys.stderr)
    if args.max_retries is not None:
        config.max_retries = args.max_retries

    try:
        summary = run_healthcheck(config)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        if not args.quiet:
            print_console(summary, config)
        if args.json:
            write_json_file(summary, config, args.json)
        if args.csv:
            write_csv_file(summary, args.csv, config)
    except (OSError, ValueError):
        print("Unable to write report; check destination and report safety.", file=sys.stderr)
        return 2

    # Exit code: 0 = ok, 1 = warnings/failures present, 2 = error.
    status = summary.overall_status
    if status in ("fail", "error"):
        return 1
    if any(not b.get("complete") for b in summary.benchmarks):
        return 1
    if status == "warn":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
