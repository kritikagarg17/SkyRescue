# Sprint 3, part 1: do few flood photos hurt?

This is a learning project and not for real emergencies. There is no GAN in this part.

## Results

Training: not run yet. After the runs, the results are in `reports/few_floods_summary.md`.

## The question

Later we want to make synthetic flood photos with a GAN. That is only useful if the classifier suffers
when it has few real flood photos. So we test this first. If 50 or even 20 flood photos are enough,
synthetic ones have nothing to repair.

| arm | flood photos in train | everything else |
| --- | --- | --- |
| B | all 368 | finished in Sprint 1, not trained again |
| B50 | 50 | exactly like B |
| B20 | 20, all of them also in the 50 | exactly like B |

"Exactly like B" means: same transforms, model, settings, seeds (42, 43, 44) and all photos of the other
four classes. Validation is the same 963 photos, 79 of them flood. The test split stays locked.

## The decision rule

**Written down before any B50 or B20 run, and not changed afterwards.** We compare the mean flood recall
on validation over the three seeds.

1. If B50 is at least 5 percentage points below B: use **50** photos.
2. Otherwise, if B20 is at least 5 points below B: use **20** photos.
3. Otherwise there is **no clear gap**. The report says so, and we discuss before building a GAN.

In whole photos: B found 222 of 237 floods (3 seeds times 79 photos), so B50 or B20 must find 210 or
fewer. The code compares these counts, so rounding cannot change the answer. It decides only when all
nine runs exist and their settings match. Code: `decide` in
[few_floods_report.py](../src/skyrescue/train/few_floods_report.py)

Why write it down first? If we chose the limit after seeing the numbers, we could always find one that
gives the answer we hoped for.

## The ideas in simple words

**A fixed list.** The 50 photos are in [few_floods_v1.csv](../splits/few_floods_v1.csv), chosen at random
with seed 42, only from train. The first 20 are the small set. The same file later decides which flood
photos the GAN may see. If the GAN saw others, it would bring extra real photos into the experiment
through the back door. Code: [few_floods.py](../src/skyrescue/data/few_floods.py)

**One photo per group.** Near-copies show the same scene. Two of them would count as two photos but
teach the model little more than one.

**Removed before the dataset is built.** The other flood photos are not only drawn less often. They are
not in the dataset at all. Code: `keep_few_floods` in [dataset.py](../src/skyrescue/train/dataset.py)

**The same epoch size.** An epoch stays at 4,503 drawn photos, although fewer different ones exist.
Otherwise B50 and B20 would also train for fewer steps, and we could not tell what made the difference.

**The sampler repeats.** It still draws all five classes equally, so about 900 floods per epoch. With 50
photos, each is drawn about 18 times per epoch, with 20 photos about 45 times. Random augmentation makes
every copy look a little different, but it is still the same scene. The risk is overfitting.

## Is the old arm B still a fair comparison?

B was trained in Sprint 1 at commit `307a34b`. Since then `dataset.py` and `run.py` have changed, only to
add the new arms, and the shared `common.py` got one new file name.

We checked that this does not change A and B. Old and new code trained both arms with seeds 42 and 43 for
3 epochs on the same dummy photos, on one processor thread and without pretrained weights. The configs,
losses, predictions and saved weights were identical. A GPU can still give slightly different numbers
from run to run, with old and new code alike.

The report uses git to list the training files that changed between the runs. If the code changes again
after this check, it says that too. If Colab now has other versions of Python or torch, the report warns.
Then a small gap could also come from the versions.

## What to keep in mind when reading the result

- One flood photo is about 1.3 percentage points of flood recall in one run.
- Three seeds are few. B alone went from 0.924 to 0.949.
- The seeds change the training but not the choice of photos. Another 50 could give another result.
- The best epoch is chosen on the same validation photos, so all scores are a little too good.

## How to run it

Open [sprint3_few_floods_colab.ipynb](../notebooks/sprint3_few_floods_colab.ipynb) in Google Colab. It
writes to `MyDrive/SkyRescue/sprint3` and only reads arm B from `MyDrive/SkyRescue/sprint1`.
