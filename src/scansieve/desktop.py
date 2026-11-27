"""Standalone portable bundle entrypoint for ScanSieve (double-click launches Web UI)."""

from __future__ import annotations

import multiprocessing
import sys


def main() -> None:
    """Entrypoint for PyInstaller portable executables."""
    multiprocessing.freeze_support()

    from scansieve.cli import app

    # When launched with no arguments (e.g. double-clicking ScanSieve.exe), start the Web UI.
    if len(sys.argv) <= 1:
        sys.argv = [sys.argv[0], "serve", "--open"]
    app()


if __name__ == "__main__":
    main()
