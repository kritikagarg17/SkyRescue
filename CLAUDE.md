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
- Sprint 2 (photo and video demo with B_seed42): done. 7 of 306 disasters missed (2.3%,
  cross-fitted). With noise, missed disasters went from 122 to 0 of 306 after the noise check, but
  89.7% of the noisy photos are NOT SURE. Golden set: 63 labels ok, 2 bad, 4 unsure. See
  `docs/SPRINT2.md`.
- Sprint 3, part 1 (do few flood photos hurt? arms B50 and B20): done, 6 of 6 runs. Floods found over
  three seeds: B 222 of 237 (93.7%), B50 194 (81.9%), B20 153 (64.6%). Decision by the fixed rule: use
  50 flood photos. See `reports/few_floods_summary.md`.
- Sprint 3, part 2 (CycleGAN, normal to flood): attempt 1 failed its review, 51 of 100 rejected with a
  limit of 50. Attempt 2, the last one: code ready, picking, training and review not run yet. See
  `docs/SPRINT3.md`.
- Training a classifier on fakes, and later sprints: not started. Do not write that code before the user
  starts that part.

## Rules

- Never invent counts or results. Anything not measured is "not run yet".
- Never commit or republish a dataset image. Academic use only. See `docs/DATA.md`.
- Never guess: an unclear folder name stops the command and is listed for the user.
- The user chooses the near-duplicate threshold after looking at the preview.
- `splits/split_v1.csv` is fixed once made. Do not use `--force`, change the seed (42) or loosen
  `verify` to make a check pass. Report the problem instead.
- `splits/few_floods_v1.csv` is fixed too: 50 train flood photos, the first 20 are the small set. It
  also decides which flood photos the GAN may see. Never use `--force` on it.
- Never change the decision rule of Sprint 3 after seeing a result. Never write to the `sprint1` folder
  in Drive; arm B is not trained again.
- The GAN may see only the 50 listed floods and one real train normal per pure group. Every photo goes
  through `AllowedPhotos` in `gan/data.py`. Validation and test photos must never reach it.
  Attempt 2 may use only the normals in `splits/floodable_v1.csv`.
- `splits/floodable_v1.csv` is picked by the user only. It is final once attempt 2 has started.
- Keep every file and result of attempt 1 unchanged, and its code path working exactly as before.
- Fixed before the GAN training: at most 50% of 100 random fakes rejected means that the attempt passes.
  Otherwise there is one last attempt. It has two changes: augmentation for the discriminators
  (planned) and only floodable originals (decided by the user after seeing attempt 1). Always say so,
  and that we cannot tell which change helped.
- The user chooses the snapshot from the grids and reviews the fakes. Never filter fakes by hand. Never
  change the limits of the GAN warnings after seeing a picture.
- Fakes, grids, review sheets and GAN weights stay in Drive or `data/`. Never commit them.
- The configs of arms A and B must stay exactly as they are, so that their finished runs stay valid.
- Do not change a demo threshold because of the video clips that were tried.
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
python -m skyrescue.data.few_floods
python -m skyrescue.train.prepare
python -m skyrescue.train.run --arms A B B50 B20 --seeds 42 43 44 --out FOLDER [--smoke]
python -m skyrescue.train.report --runs FOLDER
python -m skyrescue.train.few_floods_report --baseline-runs SPRINT1 --runs SPRINT3
python -m skyrescue.gan.space --out GAN [--attempt 2]
python -m skyrescue.gan.floodable [--out GAN] [--force] [--check]
python -m skyrescue.gan.train --out GAN [--attempt 2] [--smoke] [--hours N]
python -m skyrescue.gan.kaggle start --input FOLDER --out GAN | pack --out GAN
python -m skyrescue.gan.choose --out GAN --snapshot N --reason "TEXT"
python -m skyrescue.gan.generate --out GAN --snapshot N
python -m skyrescue.gan.review --out GAN [--reject NUMBERS]
python -m skyrescue.gan.report --out GAN
python -m skyrescue.gan.apply --out GAN --input FOLDER [--output FOLDER]
python -m skyrescue.demo.calibrate
python -m skyrescue.demo.robustness
python -m skyrescue.demo.golden sheet | mark --bad N --unsure N | run [--save]
python -m skyrescue.demo.app
ruff check . && ruff format --check . && pytest
```
