# SkyRescue

SkyRescue sorts aerial and drone photos into five classes: collapsed building, fire, flood,
traffic and normal.

This is a learning project. It is **not** a real emergency tool and must not be used as one.

## Status

| Sprint | Content | Status |
| --- | --- | --- |
| 0 | Download, check and split the data | done, see [split summary](reports/split_summary.md) |
| 1 | ResNet-18 baseline classifier | done: validation macro-F1 0.947 (arm A) and 0.946 (arm B), a tie, see [baseline summary](reports/baseline_summary.md) |
| 2 | Photo and video demo | done: 2.3% of validation disasters missed (cross-fitted), against 4.9% without our rule, see [Sprint 2](docs/SPRINT2.md) |
| 3, part 1 | Do few flood photos hurt the classifier? | done: yes. Validation flood recall falls from 93.7% to 81.9% with 50 flood photos, see [few floods summary](reports/few_floods_summary.md) |
| 3, part 2 | CycleGAN (normal to flood), trained and reviewed | attempt 1 failed its review (51 of 100 fakes rejected, limit 50). The last attempt is not run yet, see [Sprint 3](docs/SPRINT3.md) |
| later | Do the synthetic floods help the classifier? A fair experiment | not started |

## Set up (Windows PowerShell, Python 3.11 or newer)

```powershell
cd C:\SkyRescue
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,train,demo]"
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

## Train with few flood photos

Open [notebooks/sprint3_few_floods_colab.ipynb](notebooks/sprint3_few_floods_colab.ipynb) in Google
Colab with a GPU and choose Run all. It needs the finished arm B runs of Sprint 1 in your Google Drive.
[docs/SPRINT3.md](docs/SPRINT3.md) explains the experiment and the decision rule.

## Train the GAN

Attempt 2 is the last one. First pick the photos that could flood with `python -m skyrescue.gan.floodable`
and commit the list. Then run [notebooks/sprint3_gan_kaggle.ipynb](notebooks/sprint3_gan_kaggle.ipynb) on
Kaggle.

Attempt 1 used Colab: open [notebooks/sprint3_gan_colab.ipynb](notebooks/sprint3_gan_colab.ipynb) in Google Colab with a GPU
and choose Run all. It needs 8 GB of free space in Google Drive, trains, shows picture grids and then
waits for your choice. [docs/SPRINT3.md](docs/SPRINT3.md) explains the GAN in simple words. The
synthetic photos are made from dataset photos, so they are never committed.

## Run the demo

The demo runs on your own computer, without a GPU. [docs/SPRINT2.md](docs/SPRINT2.md) explains how it
works. All commands run from the project folder with the environment switched on:

```powershell
cd C:\SkyRescue
.\.venv\Scripts\Activate.ps1
```

**Once, before the first start**

1. Install the extras, see [Set up](#set-up-windows-powershell-python-311-or-newer).
2. Copy `best_model.pt` and `config.json` of the run `B_seed42` from Google Drive into
   `models\B_seed42\`. Git ignores this folder.
3. `python -m skyrescue.train.prepare` checks that the raw photos are the right ones.
4. `python -m skyrescue.demo.calibrate` chooses the settings on validation. It writes
   `configs/demo_b_seed42.json` and `reports/demo_calibration.md`.
5. `python -m skyrescue.demo.robustness` tests damaged photos and writes `reports/demo_robustness.md`.

**Check the golden photos**

1. `python -m skyrescue.demo.golden sheet` draws numbered photos in `data/interim`. Never share them.
2. `python -m skyrescue.demo.golden mark --bad 3 17 --unsure 8` saves which labels look wrong. The
   numbers are only an example. All others are saved as ok.
3. `python -m skyrescue.demo.golden run` saves the answers of the demo. Later runs list what changed.

**Show the demo**

1. `python -m skyrescue.demo.app`
2. Open http://127.0.0.1:7860 in a browser.
3. Photo tab: choose an aerial photo and click "Check photo".
4. Video tab: choose an aerial video and click "Check video". Only the first 3 minutes are checked.
5. Press Ctrl+C in PowerShell to stop.

**What happens to uploaded files**

The page is reachable only from your own computer. Uploads and results **are** written to disk, in one
temporary folder. While the demo runs, Gradio looks every 10 minutes and deletes its files that are
older than one hour. When you stop the demo with Ctrl+C, the whole folder is deleted. If the program
crashes or the window is closed, a folder that starts with `skyrescue_` can stay in the temporary
folder of Windows (`%TEMP%`). You can delete it by hand.

## Checks

```powershell
ruff check .
ruff format --check .
pytest
```

## Data and licence

See [docs/DATA.md](docs/DATA.md). Academic use only. No dataset image is ever committed.
