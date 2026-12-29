# Optional Kaggle credentials

The flower path can use the Kaggle `imsparsh/flowers-dataset` split when credentials already exist on the machine.

## Required local file

- Path: `~/.kaggle/kaggle.json`
- Mode must be `600` (`-rw-------`)
- This file must **never** be copied into the repository

## If the file is missing

The runner skips Kaggle and trains from the public TensorFlow tarball:

https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz

## How to add credentials later

1. Sign in at https://www.kaggle.com and create an API token.
2. Save the downloaded JSON as `~/.kaggle/kaggle.json`.
3. Run `chmod 600 ~/.kaggle/kaggle.json`.
4. Re-run `./setup_flowers.sh`.

Kaggle `test/` photos are unlabeled. Holdout accuracy always comes from a stratified split of labeled train images.
