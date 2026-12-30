# GAN: summary

Written by `python -m skyrescue.gan.report`. Do not edit by hand.

Only train photos were used. No classifier has seen a fake yet.

**Attempt 1 failed the review. One last attempt with augmentation is allowed.**

## Attempt 1, as first planned

**This attempt fails.** Rejected: 51 of 100 (51.0%). The rule was fixed before the training: at most 50% may be rejected.

Snapshot: step 30000, chosen by a person from grids of train photos, before any classifier saw a fake. Reason: PUT YOUR OWN SENTENCE HERE

### Warnings

- The training sessions used different python: 3.13.16, 3.13.18.
- The training sessions used different torch: 2.11.0+cu130, 2.14.1+cu130.
- The training sessions used different torchvision: 0.26.0+cu130, 0.29.1+cu130.

### Are the fakes as sharp as real floods?

| median of | photos | sharpness | noise | brightness | contrast |
| --- | --- | --- | --- | --- | --- |
| real floods | 50 | 758.43 | 2.41 | 118.30 | 43.58 |
| fakes | 318 | 499.46 | 1.94 | 114.83 | 44.13 |
| their originals | 318 | 702.40 | 2.38 | 109.98 | 44.40 |

### Losses

![Losses of attempt 1](figures/gan_losses_attempt1.png)

They show whether the training was stable, not whether the pictures are good.

### Variety and change of the 12 grid photos

| step | variety of the fakes | average pixel change |
| --- | --- | --- |
| 2000 | 83% | 12.5% |
| 4000 | 82% | 11.2% |
| 6000 | 76% | 11.1% |
| 8000 | 76% | 11.1% |
| 10000 | 73% | 10.9% |
| 12000 | 82% | 11.4% |
| 14000 | 79% | 11.2% |
| 16000 | 85% | 11.1% |
| 18000 | 80% | 10.5% |
| 20000 | 73% | 10.5% |
| 22000 | 80% | 10.7% |
| 24000 | 81% | 10.8% |
| 26000 | 94% | 10.8% |
| 28000 | 86% | 11.2% |
| 30000 | 82% | 10.4% |
| 32000 | 89% | 10.9% |
| 34000 | 85% | 10.8% |
| 36000 | 87% | 11.4% |
| 38000 | 91% | 11.2% |
| 40000 | 88% | 11.5% |

### Settings

| setting | value |
| --- | --- |
| attempt | 1 |
| augment | False |
| steps | 40000 |
| save_every | 2000 |
| snapshots | [20000, 25000, 30000, 35000, 40000] |
| crop | 192 |
| batch_size | 1 |
| learning_rate | 0.0002 |
| betas | [0.5, 0.999] |
| cycle_weight | 10 |
| identity_weight | 5 |
| pool_size | 50 |
| blocks | 6 |
| width | 64 |
| grid_photos | 12 |
| seed | 42 |
| split_sha256 | ff08527157606bbdc982e3be77dde2c1b76b88f0c819adc7d1aa0344f3e1a4d5 |
| few_floods_sha256 | 3b63455c7d0d66e25119507bc53496770b1e5a1fef165e13fefd2489fa3362ea |
| smoke | False |

### Training sessions

| after step | commit | Python | torch | GPU |
| --- | --- | --- | --- | --- |
| 0 | 232d04f5039251984687d08210c611c31d57daf9 | 3.13.18 | 2.14.1+cu130 | Tesla T4 |
| 6000 | 232d04f5039251984687d08210c611c31d57daf9 | 3.13.18 | 2.14.1+cu130 | Tesla T4 |
| 20000 | 232d04f5039251984687d08210c611c31d57daf9 | 3.13.16 | 2.11.0+cu130 | Tesla T4 |

## How to read this

- One person made the review and could see which picture was the fake.
- Good looks do not prove that the fakes help a classifier. That is tested next.
- Variety: how much the fakes differ from each other, compared with their originals.
- Sharpness: how strongly the edges vary. Noise also makes this number larger.
