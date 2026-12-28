# SkyRescue

Sorts aerial/drone photos into five classes: `collapsed_building`, `fire`, `flood`, `traffic`,
`normal`, with a ResNet-18 classifier and a photo and video demo. A later sprint adds a CycleGAN
(normal to flood) tested in a fair experiment. This is a learning and CV project, not a real
emergency tool.

## Sprint status

- Sprint 0 (data check): done. The user ran it on the real data and chose threshold 10. The split is
  locked. Numbers: `reports/`.
- Sprint 1 (baseline ResNet-18, arms A and B): done, 6 of 6 runs. Validation macro-F1: A 0.947
  (0.928 to 0.957), B 0.946 (0.943 to 0.949). A tie. See `reports/baseline_summary.md`.
- Sprint 2 (photo and video demo with B_seed42): run on real data before the noise check:
  7 of 306 disasters missed (2.3%, cross-fitted), but 122 of 306 with noise. The noise check was added
  after that. Results with it, and the golden set: not run yet. See `docs/SPRINT2.md`.
- Later sprints: not started. Do not write GAN code before the user starts that sprint.

## Rules

- Never invent counts or results. Anything not measured is "not run yet".
- Never commit or republish a dataset image. Academic use only. See `docs/DATA.md`.
- Never guess: an unclear folder name stops the command and is listed for the user.
- The user chooses the near-duplicate threshold after looking at the preview.
- `splits/split_v1.csv` is fixed once made. Do not use `--force`, change the seed (42) or loosen
  `verify` to make a check pass. Report the problem instead.
- Golden candidates come from validation only, never test.
- The test split stays locked until Sprint 4: never pass `allow_test=True` before that. Every choice
  is made on validation.
- Never report smoke runs. The only images allowed in git are charts in `reports/figures/`.
- Dependencies: pillow, imagehash, numpy, pandas, matplotlib, scikit-learn>=1.8; torch and
  torchvision (extra `train`); gradio, opencv-python-headless and imageio-ffmpeg (extra `demo`); pytest
  and ruff (extra `dev`). Ask the user before adding anything else.
- The demo model is B_seed42. Weights stay in `models/` and are never committed.
- Everything that shows or measures a prediction uses `demo/predictor.py`. Inside the project images
  are RGB; `demo/colours.py` is the only place that converts from OpenCV's BGR.
- Do not tune anything on the robustness report or on the golden set. The noise check was added after
  seeing that report, so never present the new noise number as independent evidence.
- Quality checks only warn. The one exception: above the noise limit, NORMAL becomes NOT SURE.
- Code must work on Windows and Linux: use pathlib, and forward slashes in saved paths. The user
  runs Windows PowerShell in `C:\SkyRescue` with Python 3.11+. Training runs on free Colab.
- Zenodo may be unreachable from a cloud session. Do not work around that; the user runs real data.
- Tests use dummy images only and no internet.
- Code style: simple, readable functions with short docstrings that say why. The user is learning
  and must explain the code in interviews.
- Work on a branch and open a PR. Do not merge it.

## Commands

```
python -m skyrescue.data.download
python -m skyrescue.data.inspect
python -m skyrescue.data.split --threshold N
python -m skyrescue.data.verify
python -m skyrescue.train.prepare
python -m skyrescue.train.run --arms A B --seeds 42 43 44 --out FOLDER [--smoke]
python -m skyrescue.train.report --runs FOLDER
python -m skyrescue.demo.calibrate
python -m skyrescue.demo.robustness
python -m skyrescue.demo.golden sheet | mark --bad N --unsure N | run [--save]
python -m skyrescue.demo.app
ruff check . && ruff format --check . && pytest
```
