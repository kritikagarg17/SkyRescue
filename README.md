# SkyRescue

SkyRescue sorts aerial and drone photos into five classes: collapsed building, fire, flood,
traffic and normal.

This is a learning project. It is **not** a real emergency tool and must not be used as one.

## Status

| Sprint | Content | Status |
| --- | --- | --- |
| 0 | Download, check and split the data | done, see [split summary](reports/split_summary.md) |
| 1 | ResNet-18 baseline classifier | code ready, training not run yet |
| later | OpenCV video demo | not started |
| later | CycleGAN (normal to flood), tested in a fair experiment | not started |

## Set up (Windows PowerShell, Python 3.11 or newer)

```powershell
cd C:\SkyRescue
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,train]"
```

On Linux or Colab, use `.venv/bin/python` or just `python` instead.

## Prepare the data

Run these from the project folder, in this order:

1. `python -m skyrescue.data.download` downloads AIDER (about 276 MB), checks it and unzips it.
2. `python -m skyrescue.data.inspect` lists the images, finds broken files and near-copies, and
   draws `data/interim/pairs_preview.png`.
3. Look at the preview. Choose the largest distance at which the pairs still show the same scene.
4. `python -m skyrescue.data.split --threshold N` divides the images 70/15/15.
5. `python -m skyrescue.data.verify` checks the split for leaks and wrong shares.

Why the near-copies matter: neighbouring video frames look almost the same. If one is in train and
the other in test, the model is tested on something it has already seen, and the score is too high.

The split is already made and locked, so to train you need only steps 1 and 5.

## Train the baseline

Open [notebooks/sprint1_colab.ipynb](notebooks/sprint1_colab.ipynb) in Google Colab with a GPU and
choose Run all. [docs/SPRINT1.md](docs/SPRINT1.md) explains the ideas and how to read the results.

## Checks

```powershell
ruff check .
ruff format --check .
pytest
```

## Data and licence

See [docs/DATA.md](docs/DATA.md). Academic use only. No dataset image is ever committed.
