"""Run lintrunner with this repository's .lintrunner.toml."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--all-files", action="store_true")
    parser.add_argument("--take", help="Comma-separated linter codes")
    parser.add_argument("--apply-patches", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args(argv)
    flags: list[str] = []
    if args.take:
        flags += ["--take", args.take]
    if args.init:
        flags.append("init")
    else:
        if args.all_files:
            flags.append("--all-files")
        if args.apply_patches:
            flags.append("--apply-patches")
        flags += args.paths
    command = [
        shutil.which("lintrunner") or "lintrunner",
        # One token: a separate value would let lintrunner read a following
        # subcommand such as `init` as a second config file.
        "--configs=.lintrunner.toml",
        *flags,
    ]
    print("Running:", subprocess.list2cmdline(command), flush=True)
    if args.dry_run:
        return 0
    env = {
        **os.environ,
        "LINTRUNNER_HOST_ROOT": str(ROOT),
        # Linters run `python3 -m lint_tool...`; prefer this interpreter.
        "PATH": str(Path(sys.executable).parent)
        + os.pathsep
        + os.environ.get("PATH", ""),
    }
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
