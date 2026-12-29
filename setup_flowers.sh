#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  ./setup.sh
fi

.venv/bin/pip install -r requirements-flowers.txt

mkdir -p data output licenses assets/baseline_pookalam

if [ ! -d data/flower_photos/daisy ]; then
  if [ ! -f data/flower_photos.tgz ]; then
    curl -L --fail --retry 3 -o data/flower_photos.tgz \
      "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
  fi
  tar -xzf data/flower_photos.tgz -C data
fi

if [ -f data/flower_photos/LICENSE.txt ]; then
  cp data/flower_photos/LICENSE.txt licenses/flower_photos_LICENSE.txt
fi

KAGGLE_JSON="${HOME}/.kaggle/kaggle.json"
if [ -f "$KAGGLE_JSON" ]; then
  MODE=$(stat -f '%Lp' "$KAGGLE_JSON" 2>/dev/null || stat -c '%a' "$KAGGLE_JSON")
  if [ "$MODE" = "600" ]; then
    mkdir -p data/kaggle_flowers
    if [ ! -d data/kaggle_flowers/train/daisy ]; then
      .venv/bin/kaggle datasets download -d imsparsh/flowers-dataset -p data/kaggle_flowers
      .venv/bin/python - <<'PY'
import zipfile
from pathlib import Path
zip_path = Path("data/kaggle_flowers/flowers-dataset.zip")
with zipfile.ZipFile(zip_path) as zf:
    zf.extractall("data/kaggle_flowers")
print("extracted", zip_path)
PY
    fi
    echo "Kaggle imsparsh split ready under data/kaggle_flowers/"
  else
    echo "Skipping Kaggle: ~/.kaggle/kaggle.json exists but mode is $MODE (need 600)."
  fi
else
  echo "Skipping Kaggle: ~/.kaggle/kaggle.json not found. See docs/KAGGLE.md."
fi

UA='PookalamNetwork/1.0 (layout-reference download; educational)'
download_ref() {
  local dest="$1"
  local url="$2"
  if [ ! -f "$dest" ]; then
    curl -L --fail --retry 3 -A "$UA" -o "$dest" "$url"
  fi
}
download_ref assets/baseline_pookalam/onam_pookalam_rajeev_nair.jpg \
  "https://commons.wikimedia.org/wiki/Special:FilePath/Onam_pookalam.jpg"
download_ref assets/baseline_pookalam/onam_flower_carpet_irvin_calicut.jpg \
  "https://commons.wikimedia.org/wiki/Special:FilePath/Onam_flower_carpet_irvin_calicut.JPG"
download_ref assets/baseline_pookalam/pib_onam_flower_carpet_thrikkunnapuzha.jpg \
  "https://commons.wikimedia.org/wiki/Special:FilePath/A_flower_carpet_designing_competition_as_part_of_the_Bharat_Nirman_Public_Information_Campaign,_organised_by_PIB,_Thiruvananthapuram,_in_view_of_the_coming_Onam_festival,_at_Thrikkunnapuzha,_Alappuzha_district.jpg"

.venv/bin/python - <<'PY'
from pathlib import Path
root = Path("data/flower_photos")
assert (root / "LICENSE.txt").is_file()
for name in ("daisy", "dandelion", "roses", "sunflowers", "tulips"):
    n = len(list((root / name).glob("*.jpg")))
    assert n > 0, name
    print(f"flower_photos/{name}: {n}")
print("setup_flowers ok")
PY

echo "Run: .venv/bin/python run_flowers.py"
