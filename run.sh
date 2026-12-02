#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
SCANSIEVE_BIN="${SCRIPT_DIR}/.venv/bin/scansieve"
PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python"

if [[ -x "${SCANSIEVE_BIN}" ]]; then
  exec "${SCANSIEVE_BIN}" serve --open "$@"
elif [[ -x "${PYTHON_BIN}" ]]; then
  exec "${PYTHON_BIN}" -m scansieve.cli serve --open "$@"
fi

echo "ScanSieve virtual environment not found at ${SCRIPT_DIR}/.venv." >&2
echo "Run:" >&2
echo "  python3 -m venv .venv" >&2
echo "  .venv/bin/python -m pip install -e '.[test]'" >&2
exit 1
