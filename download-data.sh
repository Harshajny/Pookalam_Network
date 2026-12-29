#!/usr/bin/env bash
# Fetch datasets used by the MNIST and flower/Iris runners.
# Public files download with no login. Kaggle originals need ~/.kaggle/kaggle.json.
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p data data/iris output

PUBLIC_ONLY=0
if [ "${1:-}" = "--public-only" ]; then
  PUBLIC_ONLY=1
fi

kaggle_ready() {
  local creds="${HOME}/.kaggle/kaggle.json"
  [ -f "$creds" ] || return 1
  local mode
  mode=$(stat -f '%Lp' "$creds" 2>/dev/null || stat -c '%a' "$creds")
  [ "$mode" = "600" ]
}

unzip_into() {
  local zip_path="$1"
  local dest="$2"
  python3 - "$zip_path" "$dest" <<'PY'
import sys, zipfile
from pathlib import Path
zip_path, dest = Path(sys.argv[1]), Path(sys.argv[2])
dest.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(zip_path) as zf:
    zf.extractall(dest)
print("extracted", zip_path, "->", dest)
PY
}

echo "== Public: Digit Recognizer train.csv (Kaggle MNIST competition mirror) =="
echo "   Kaggle source: https://www.kaggle.com/competitions/digit-recognizer/data"
if [ -f data/train.csv ]; then
  echo "   data/train.csv already present"
else
  curl -L --fail --retry 3 -o data/train.csv \
    "https://github.com/wehrley/Kaggle-Digit-Recognizer/raw/master/train.csv"
fi

echo "== Public: TensorFlow flower_photos (same Flickr set as Kaggle imsparsh) =="
echo "   Public tarball: https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
echo "   Kaggle card:    https://www.kaggle.com/datasets/imsparsh/flowers-dataset"
if [ -d data/flower_photos/daisy ]; then
  echo "   data/flower_photos already present"
else
  if [ ! -f data/flower_photos.tgz ]; then
    curl -L --fail --retry 3 -o data/flower_photos.tgz \
      "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
  fi
  tar -xzf data/flower_photos.tgz -C data
fi

echo "== Public: Iris table (UCI / sklearn-compatible columns) =="
echo "   UCI:    https://archive.ics.uci.edu/dataset/53/iris"
echo "   Kaggle: https://www.kaggle.com/datasets/uciml/iris"
if [ -f data/iris/Iris.csv ]; then
  echo "   data/iris/Iris.csv already present"
else
  curl -L --fail --retry 3 -o data/iris/iris.data \
    "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
  python3 - <<'PY'
import csv
from pathlib import Path
src = Path("data/iris/iris.data")
dst = Path("data/iris/Iris.csv")
rows = [line.strip() for line in src.read_text().splitlines() if line.strip()]
with dst.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Id", "SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm", "Species"])
    for i, line in enumerate(rows, start=1):
        parts = line.split(",")
        w.writerow([i, parts[0], parts[1], parts[2], parts[3], parts[4]])
print("wrote", dst, "rows", len(rows))
PY
fi

if [ "$PUBLIC_ONLY" -eq 1 ]; then
  echo "Public downloads done (--public-only)."
  exit 0
fi

echo "== Kaggle originals (login / competition rules) =="
if kaggle_ready; then
  if [ ! -x .venv/bin/kaggle ]; then
    echo "   Install Kaggle CLI first: ./setup.sh && .venv/bin/pip install -r requirements-flowers.txt"
    echo "   Then re-run ./download-data.sh"
  else
    if [ -f data/kaggle_digit_recognizer/train.csv ]; then
      echo "   Official Digit Recognizer files already present"
    else
      echo "   Downloading competition digit-recognizer"
      echo "   Accept rules first: https://www.kaggle.com/competitions/digit-recognizer/rules"
      mkdir -p data/kaggle_digit_recognizer
      if .venv/bin/kaggle competitions download -c digit-recognizer -p data/kaggle_digit_recognizer; then
        if [ -f data/kaggle_digit_recognizer/digit-recognizer.zip ]; then
          unzip_into data/kaggle_digit_recognizer/digit-recognizer.zip data/kaggle_digit_recognizer
        fi
        if [ -f data/kaggle_digit_recognizer/train.csv ]; then
          cp data/kaggle_digit_recognizer/train.csv data/train.csv
        fi
      else
        echo "   Official Digit Recognizer download failed. Public train.csv mirror is still used."
      fi
    fi

    if [ -d data/kaggle_flowers/train/daisy ]; then
      echo "   imsparsh flowers split already present"
    else
      echo "   Downloading dataset imsparsh/flowers-dataset"
      mkdir -p data/kaggle_flowers
      if .venv/bin/kaggle datasets download -d imsparsh/flowers-dataset -p data/kaggle_flowers; then
        unzip_into data/kaggle_flowers/flowers-dataset.zip data/kaggle_flowers
      else
        echo "   Kaggle flowers download failed. TensorFlow flower_photos remain the fallback."
      fi
    fi

    if [ -f data/kaggle_iris/Iris.csv ]; then
      echo "   Kaggle uciml/iris already present"
    else
      echo "   Downloading dataset uciml/iris"
      mkdir -p data/kaggle_iris
      if .venv/bin/kaggle datasets download -d uciml/iris -p data/kaggle_iris; then
        for zip_path in data/kaggle_iris/*.zip; do
          [ -f "$zip_path" ] && unzip_into "$zip_path" data/kaggle_iris
        done
      else
        echo "   Kaggle Iris download failed. Public data/iris/Iris.csv is still used."
      fi
    fi
  fi
else
  cat <<'EOF'
   Kaggle credentials not ready. Public files above are enough to run.

   Private / login-gated Kaggle sources used by this project:
     1. Digit Recognizer competition (MNIST train.csv)
        https://www.kaggle.com/competitions/digit-recognizer/data
        Accept the competition rules, then download train.csv.
     2. Flowers dataset (imsparsh)
        https://www.kaggle.com/datasets/imsparsh/flowers-dataset
        Download the zip, unpack into data/kaggle_flowers/
        so that data/kaggle_flowers/train/daisy exists.
     3. Iris dataset (uciml)
        https://www.kaggle.com/datasets/uciml/iris
        Optional. Public UCI/sklearn Iris is already written to data/iris/Iris.csv.

   API setup:
     - Sign in at https://www.kaggle.com
     - Account -> Create New API Token (downloads kaggle.json)
     - mkdir -p ~/.kaggle
     - mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
     - chmod 600 ~/.kaggle/kaggle.json
     - Never copy kaggle.json into this repo
     - ./setup.sh && .venv/bin/pip install -r requirements-flowers.txt
     - ./download-data.sh

   Manual setup without the API:
     - Download each zip/CSV from the Kaggle pages above while signed in
     - Place Digit Recognizer train.csv at data/train.csv
     - Unpack flowers into data/kaggle_flowers/
     - Optional: place Kaggle Iris.csv at data/kaggle_iris/Iris.csv
EOF
fi

python3 - <<'PY'
import csv
from pathlib import Path
p = Path("data/train.csv")
assert p.is_file(), "data/train.csv missing"
with p.open() as f:
    r = csv.reader(f)
    header = next(r)
    rows = sum(1 for _ in r)
assert header[0] == "label" and len(header) == 785 and rows == 42000, (header[0], len(header), rows)
print(f"data/train.csv ok: {rows} rows x {len(header)} cols")
root = Path("data/flower_photos")
assert (root / "LICENSE.txt").is_file()
for name in ("daisy", "dandelion", "roses", "sunflowers", "tulips"):
    n = len(list((root / name).glob("*.jpg")))
    assert n > 0, name
    print(f"flower_photos/{name}: {n}")
assert Path("data/iris/Iris.csv").is_file()
print("download-data ok")
PY
