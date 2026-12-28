# Sprint 1: the baseline classifier

## Results

All six runs are finished. Mean over three seeds on validation, with the smallest and largest value
in brackets. Everything else is in [baseline_summary.md](../reports/baseline_summary.md).

| arm | macro-F1 | flood recall | false-alarm rate |
| --- | --- | --- | --- |
| A | 0.947 (0.928 to 0.957) | 0.928 (0.911 to 0.962) | 0.025 (0.015 to 0.032) |
| B | 0.946 (0.943 to 0.949) | 0.937 (0.924 to 0.949) | 0.021 (0.014 to 0.030) |
| always normal | 0.162 | 0.000 | 0.000 |

The ranges of A and B overlap, so this experiment does not show that random augmentation helps or
hurts. Both arms are far better than always saying "normal".

## The question

Does random augmentation help a pretrained ResNet-18 on our photos? We train two arms that are the
same except for the training transforms, with three seeds each.

| | arm A | arm B |
| --- | --- | --- |
| crop | resize to 256, center crop 224 | random crop of 70% to 100% of the photo, resized to 224 |
| flip | no | left-right, half of the time |
| rotation | no | up to 10 degrees |
| colour | no | brightness, contrast and saturation change by up to 20% |

There is no vertical flip, because many photos show the sky and the sky is never at the bottom.

Fixed for both arms: AdamW, learning rate 1e-4, weight decay 1e-4, batch size 32, at most 15 epochs,
stop after 4 epochs without a better score. See `SETTINGS` in
[run.py](../src/skyrescue/train/run.py).

## The ideas in simple words

**Transfer learning.** Our ResNet-18 has already learned to see edges, textures and shapes from more
than a million ImageNet photos. We replace only its last layer, which named 1000 things, with one for
our 5 classes. Then we train the whole network gently on our photos. This needs far fewer photos than
starting from nothing. Code: [model.py](../src/skyrescue/train/model.py)

**Batch.** The model does not look at one photo at a time but at 32. It then changes its weights once,
a little, to make the error on those 32 smaller. Code: `train_one_epoch` in
[run.py](../src/skyrescue/train/run.py)

**Epoch.** One round of training on as many photos as there are in train (4,503). After each epoch we
measure the model on validation. Code: `train_run` in [run.py](../src/skyrescue/train/run.py)

**Overfitting.** The model starts to learn the training photos by heart instead of the general idea.
You see it when the train loss keeps falling while the validation loss rises. We stop early and keep
the epoch with the best validation score. Code: `train_run` in
[run.py](../src/skyrescue/train/run.py), charts: `draw_learning_curves` in
[report.py](../src/skyrescue/train/report.py)

**Augmentation.** Each time a photo is used, it is changed a little: another crop, a flip, a small
turn, other colours. A flood is still a flood after that. The model never sees exactly the same
pixels twice, so learning by heart is harder. Validation photos are never changed at random. Code:
`train_transform` in [dataset.py](../src/skyrescue/train/dataset.py)

**Sampler.** About 68% of our photos are `normal`. Without help, the model could score well by almost
always saying "normal". The sampler draws every class equally often, so photos from small classes are
drawn several times per epoch and many normal photos are left out of that epoch. The loss has no class
weights, because that would correct the same problem twice. Code: `balanced_sampler` in
[dataset.py](../src/skyrescue/train/dataset.py)

**Macro-F1.** Precision asks: when the model says "flood", how often is it right? Recall asks: of all
real floods, how many did it find? F1 is one number that is high only when both are high. Macro-F1 is
the plain average of the five F1 scores, so 79 flood photos count as much as 657 normal ones. Code:
`compute_metrics` in [metrics.py](../src/skyrescue/train/metrics.py)

## How to read the results

- **Always normal** is a rule that never looks at the photo. A useful model must clearly beat its
  macro-F1.
- **Flood recall** moves by 1/79, about 1.3 percentage points, for every single flood photo.
- **Three seeds** show how much the score changes by luck. If the ranges of the two arms overlap, we
  cannot say that one is better.
- **Validation scores are a little too good**, because we also use validation to choose the best epoch.
- **The test split is locked** until Sprint 4. `select_split` in
  [dataset.py](../src/skyrescue/train/dataset.py) raises an error if anything asks for it.

## Can the runs be repeated exactly?

Almost. Python, numpy, torch, the sampler and the loader workers all get a fixed seed. Some GPU
calculations still give slightly different results from run to run, and so do other GPUs and other
torch versions. Each run therefore saves its git commit, versions and GPU name in `environment.json`,
and the report warns if they differ.

## Run folders

| File | Content |
| --- | --- |
| `config.json` | all settings; a finished run is skipped only if these are unchanged |
| `environment.json` | git commit, Python, torch and torchvision versions, GPU |
| `history.csv` | losses, macro-F1 and time per epoch |
| `best_model.pt` | the weights of the best epoch |
| `val_predictions.csv` | true class, predicted class and five probabilities per validation photo |
| `metrics.json` | best epoch and metrics |
| `done` | written last; without it the run is unfinished and starts again |

To run it, open [notebooks/sprint1_colab.ipynb](../notebooks/sprint1_colab.ipynb) in Google Colab.
