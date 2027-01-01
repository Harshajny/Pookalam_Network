#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  ./setup.sh
fi

.venv/bin/pip install -r requirements-flowers.txt

mkdir -p data output licenses assets/baseline_pookalam
./download-data.sh

if [ -f data/flower_photos/LICENSE.txt ]; then
  cp data/flower_photos/LICENSE.txt licenses/flower_photos_LICENSE.txt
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
