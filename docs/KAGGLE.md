# Kaggle credentials and private downloads

Some sources used by this project are Kaggle-hosted and need a signed-in account.

## Required local file

- Path: `~/.kaggle/kaggle.json`
- Mode must be `600` (`-rw-------`)
- Never copy this file into the repository

## Create the token

1. Sign in at https://www.kaggle.com
2. Account → Create New API Token
3. Move the downloaded file:

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

## What the token unlocks

| Source | URL | Extra step |
|---|---|---|
| Digit Recognizer | https://www.kaggle.com/competitions/digit-recognizer/data | Accept competition rules first |
| Flowers dataset | https://www.kaggle.com/datasets/imsparsh/flowers-dataset | Dataset download |
| Iris | https://www.kaggle.com/datasets/uciml/iris | Optional |

Then:

```bash
./setup.sh
.venv/bin/pip install -r requirements-flowers.txt
./download-data.sh
```

## If you do not want to use the API

Download the same files manually from the URLs above and place them as described in `docs/DATA.md`.

## If credentials are missing

`./download-data.sh` still fetches the public mirrors:

- Digit Recognizer `train.csv` from the public GitHub mirror
- TensorFlow `flower_photos.tgz`
- UCI Iris

The flower runner prefers `data/kaggle_flowers/train/` when that folder exists. Otherwise it trains on `data/flower_photos/`.
