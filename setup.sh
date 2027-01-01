#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if command -v python3.12 >/dev/null 2>&1; then
  PY=python3.12
else
  PY=python3
fi

"$PY" -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -r requirements.txt

mkdir -p data output
./download-data.sh --public-only

echo "Run: .venv/bin/python run.py"
