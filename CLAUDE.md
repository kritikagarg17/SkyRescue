# SkyRescue

Sorts aerial/drone photos into five classes: `collapsed_building`, `fire`, `flood`, `traffic`,
`normal`. Later sprints add a ResNet-18 classifier, an OpenCV video demo, and a CycleGAN (normal to
flood) tested in a fair experiment. This is a learning and CV project, not a real emergency tool.

## Sprint status

- Sprint 0 (data check): done. The user ran it on the real data and chose threshold 10. The split is
  locked. Numbers: `reports/`.
- Sprint 1 (baseline ResNet-18, arms A and B): code and tests written. Real training: not run yet.
  See `docs/SPRINT1.md`.
- Later sprints: not started. Do not write GAN, OpenCV, video, Grad-CAM or demo code before the user
  starts that sprint.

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
  torchvision (extra `train`); pytest and ruff (extra `dev`). Ask the user before adding anything else.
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
ruff check . && ruff format --check . && pytest
```
