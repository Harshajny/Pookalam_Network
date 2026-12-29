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
if [ ! -f data/train.csv ]; then
  curl -L --fail --retry 3 -o data/train.csv \
    "https://github.com/wehrley/Kaggle-Digit-Recognizer/raw/master/train.csv"
fi

.venv/bin/python - <<'PY'
import csv
with open("data/train.csv") as f:
    r = csv.reader(f)
    header = next(r)
    rows = sum(1 for _ in r)
assert header[0] == "label" and len(header) == 785 and rows == 42000, (header[0], len(header), rows)
print(f"data/train.csv ok: {rows} rows x {len(header)} cols")
PY

echo "Run: .venv/bin/python run.py"
