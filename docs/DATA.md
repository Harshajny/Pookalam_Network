# Data sources and download

Datasets are **not** committed. GitHub blocks files over 100 MB, and the unpacked flower/MNIST trees are hundreds of megabytes. Fetch them with:

```bash
./download-data.sh
```

Public-only (no Kaggle login):

```bash
./download-data.sh --public-only
```

## Public sources (no login)

| Local path | Origin | Used for |
|---|---|---|
| `data/train.csv` | Public GitHub mirror of Kaggle Digit Recognizer `train.csv`. Competition page: https://www.kaggle.com/competitions/digit-recognizer/data Mirror: https://github.com/wehrley/Kaggle-Digit-Recognizer/raw/master/train.csv | MNIST `run.py` |
| `data/flower_photos/` | TensorFlow Flowers tarball: https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz Same Flickr photos as Kaggle imsparsh, CC BY 2.0 | Flower fallback |
| `data/iris/Iris.csv` | UCI Iris: https://archive.ics.uci.edu/dataset/53/iris Columns match Kaggle `uciml/iris` | Iris baseline |

## Private / login-gated Kaggle sources

These need a Kaggle account. Do **not** put credentials in the repo.

| Kaggle reference | Local path after download | Notes |
|---|---|---|
| https://www.kaggle.com/competitions/digit-recognizer/data | `data/kaggle_digit_recognizer/train.csv` copied to `data/train.csv` | Must accept competition rules |
| https://www.kaggle.com/datasets/imsparsh/flowers-dataset | `data/kaggle_flowers/train/{daisy,dandelion,rose,sunflower,tulip}` | Preferred flower split. `test/` is unlabeled |
| https://www.kaggle.com/datasets/uciml/iris | `data/kaggle_iris/Iris.csv` | Optional. Public Iris CSV is enough |

### API token

1. Sign in at https://www.kaggle.com and create an API token.
2. Save it as `~/.kaggle/kaggle.json`.
3. `chmod 600 ~/.kaggle/kaggle.json`
4. `./setup.sh && .venv/bin/pip install -r requirements-flowers.txt`
5. `./download-data.sh`

`kaggle.json` must stay in `~/.kaggle/`, mode `600`. Never commit it.

### Manual download

1. Sign in to Kaggle and open the three URLs above.
2. Download `train.csv` from Digit Recognizer and save it as `data/train.csv`.
3. Download the imsparsh flowers zip and unpack it to `data/kaggle_flowers/` so `data/kaggle_flowers/train/daisy` exists.
4. Optional: download uciml Iris and place `Iris.csv` under `data/kaggle_iris/`.

If Kaggle files are missing, the runners use the public MNIST mirror, TensorFlow flower photos, and UCI Iris.
