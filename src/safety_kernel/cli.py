"""Command-line interface for the Safety Kernel reproduction pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from safety_kernel.pipeline.stages import COMMANDS, summary
from safety_kernel.privacy import audit_repository


EXIT_OK = 0
EXIT_USAGE = 2
EXIT_VALIDATION = 3
EXIT_RUNTIME = 4
EXIT_PRIVACY = 5


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="safety-kernel", description="Reproduce Safety Kernel paper stages")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate-config", help="validate experiment and referenced config shapes")
    validate.add_argument("config", metavar="CONFIG")
    audit = subparsers.add_parser("audit-repository", help="audit release source for private material")
    audit.add_argument("root", metavar="ROOT")
    for name in COMMANDS:
        stage = subparsers.add_parser(name, help=f"run the {name} stage")
        stage.add_argument("--config", required=True, metavar="CONFIG")
        stage.add_argument("--dry-run", action="store_true", help="validate contracts without loading assets")
    return parser


def _print(value) -> None:
    print(json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")))


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "validate-config":
            _print(summary(arguments.config))
            return EXIT_OK
        if arguments.command == "audit-repository":
            findings = audit_repository(arguments.root)
            _print({"status": "safe" if not findings else "unsafe", "findings": [finding.__dict__ for finding in findings]})
            return EXIT_OK if not findings else EXIT_PRIVACY
        _print(COMMANDS[arguments.command](arguments.config, arguments.dry_run))
        return EXIT_OK
    except (KeyError, TypeError, ValueError) as error:
        print(f"configuration error: {error}", file=sys.stderr)
        return EXIT_VALIDATION
    except Exception as error:
        print(f"runtime error: {error}", file=sys.stderr)
        return EXIT_RUNTIME


if __name__ == "__main__":
    raise SystemExit(main())
