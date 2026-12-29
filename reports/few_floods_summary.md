# Few flood photos: summary

Written by `python -m skyrescue.train.few_floods_report`. Do not edit by hand.

All numbers are from the validation split. The test split is locked until Sprint 4.

## Warnings

- The runs used different values for git_commit. 307a34bc55ce62bc735edf3504a28ce415930902: B_seed42, B_seed43, B_seed44; 13683a3872033da35bed0ca48c10c72d3fac0b75: B50_seed42, B50_seed43, B50_seed44, B20_seed42, B20_seed43, B20_seed44.

## Decision

The rule was fixed before training: use 50 photos if B50 finds at least 5 percentage points fewer floods than B. Otherwise use 20 if B20 does. Otherwise there is no clear gap.

**Use 50 flood photos.** B50 is far enough below B.

Floods found over three seeds: B 222 of 237 (93.7%), B50 194 of 237 (81.9%), B20 153 of 237 (64.6%).

Below arm B: B50 11.8 points and B20 29.1 points.

## Results per arm

Mean over the seeds, with the smallest and largest value in brackets.

| arm | runs | flood recall | flood precision | macro-F1 | false-alarm rate |
| --- | --- | --- | --- | --- | --- |
| B | 3 of 3 | 0.937 (0.924 to 0.949) | 0.978 (0.973 to 0.987) | 0.946 (0.943 to 0.949) | 0.021 (0.014 to 0.030) |
| B50 | 3 of 3 | 0.819 (0.759 to 0.911) | 0.939 (0.847 to 1.000) | 0.912 (0.909 to 0.914) | 0.035 (0.020 to 0.064) |
| B20 | 3 of 3 | 0.646 (0.557 to 0.734) | 0.958 (0.892 to 1.000) | 0.885 (0.876 to 0.898) | 0.045 (0.027 to 0.068) |

![Results per arm](figures/few_floods_metrics.png)

- Arm B: random augmentation and all flood photos in train. B50 and B20: the same, with only 50 or 20 flood photos.
- False-alarm rate: normal photos predicted as any disaster. Lower is better.
- One flood photo is 1/79 = 1.3 percentage points of flood recall.
- Three seeds are few. They show how much the training varies by luck, but not how much the choice of the 50 photos matters: that choice was made only once.
- The best epoch was chosen on these same photos, so the scores are a little too good.

## What missed floods were called

Counts over all finished runs of an arm. The same photo can be missed in several runs.

| arm | runs | missed | collapsed_building | fire | traffic | normal |
| --- | --- | --- | --- | --- | --- | --- |
| B | 3 | 15 | 0 | 0 | 1 | 14 |
| B50 | 3 | 43 | 1 | 1 | 4 | 37 |
| B20 | 3 | 84 | 1 | 2 | 4 | 77 |

![What missed floods were called](figures/few_floods_missed.png)

## Was the training code the same?

Arm B was trained in Sprint 1, at an older commit, and was not trained again.

- Changed between `307a34bc55ce62bc735edf3504a28ce415930902` (B) and `13683a3872033da35bed0ca48c10c72d3fac0b75` (new arms): src/skyrescue/data/common.py, src/skyrescue/data/few_floods.py, src/skyrescue/train/dataset.py, src/skyrescue/train/run.py. This does not affect the result of arm B: old and new code gave identical results for arms A and B on dummy photos, on one processor. See `docs/SPRINT3.md`.

## Runs

| run | best epoch | epochs | commit | Python | torch | torchvision | GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B_seed42 | 6 | 10 | 307a34bc55ce62bc735edf3504a28ce415930902 | 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | Tesla T4 |
| B_seed43 | 4 | 8 | 307a34bc55ce62bc735edf3504a28ce415930902 | 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | Tesla T4 |
| B_seed44 | 9 | 13 | 307a34bc55ce62bc735edf3504a28ce415930902 | 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | Tesla T4 |
| B50_seed42 | 5 | 9 | 13683a3872033da35bed0ca48c10c72d3fac0b75 | 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | Tesla T4 |
| B50_seed43 | 1 | 5 | 13683a3872033da35bed0ca48c10c72d3fac0b75 | 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | Tesla T4 |
| B50_seed44 | 1 | 5 | 13683a3872033da35bed0ca48c10c72d3fac0b75 | 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | Tesla T4 |
| B20_seed42 | 5 | 9 | 13683a3872033da35bed0ca48c10c72d3fac0b75 | 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | Tesla T4 |
| B20_seed43 | 1 | 5 | 13683a3872033da35bed0ca48c10c72d3fac0b75 | 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | Tesla T4 |
| B20_seed44 | 3 | 7 | 13683a3872033da35bed0ca48c10c72d3fac0b75 | 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | Tesla T4 |
