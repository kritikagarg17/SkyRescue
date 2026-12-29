# Sprint 3

This is a learning project and not for real emergencies.

- [Part 1: do few flood photos hurt?](#part-1-do-few-flood-photos-hurt) Done. Yes, so we use 50.
- [Part 2: a GAN that paints floods](#part-2-a-gan-that-paints-floods) Attempt 1 failed its
  review. The last attempt is not run yet.

# Part 1: do few flood photos hurt?

There is no GAN in this part.

## Results

All six new runs are finished. Numbers are from validation, over three seeds:

| arm | floods found | flood recall | below arm B |
| --- | --- | --- | --- |
| B, all 368 flood photos | 222 of 237 | 93.7% | |
| B50 | 194 of 237 | 81.9% | 11.8 points |
| B20 | 153 of 237 | 64.6% | 29.1 points |

**Decision: use 50 flood photos.** The rule below asks for a gap of at least 5 points, and B50 is 11.8
points below B. Most missed floods were called normal: 37 of 43 for B50. The seeds of B50 differ a lot,
from 75.9% to 91.1%. All tables: [few_floods_summary.md](../reports/few_floods_summary.md)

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

# Part 2: a GAN that paints floods

## Results

**Attempt 1 failed: 51 of 100 fakes rejected, and at most 50 were allowed.** All numbers:
[gan_summary.md](../reports/gan_summary.md). Attempt 2, the last one: not run yet.

Two things went wrong. Many originals cannot flood, for example sky, open sea, fireworks or northern
lights. And some fakes only change the colours.

### What to know about the choice and the review of attempt 1

This was reported by the person who did both. The saved files do not show it.

- **The reason was left as a placeholder by mistake.** The report therefore says "PUT YOUR OWN SENTENCE
  HERE". Step 30000 was suggested by an AI assistant that looked at the grids. `choose` now refuses such
  texts. The old files stay as they are.
- **The 100 fakes were reviewed twice.** First 34 were rejected, which would have passed. Then an AI second
  reviewer looked at 16 of them and disagreed on 7, the rule was made clearer, and 51 were rejected. The
  second review counts. So the result depends on how strictly the question is read, and it is close to the
  limit.

## The question

Can a network learn from only 50 flood photos to paint a believable flood into a normal photo? This part
only makes and judges pictures. **No classifier sees a fake yet.** Whether the fakes help is a separate
experiment.

## CycleGAN in simple words

We have normal photos and flood photos, but never the same place dry and flooded. So we cannot show the
network the right answer. CycleGAN works without such pairs. It has four networks:

- **Two painters (generators).** One turns normal into flood, the other turns flood into normal.
- **Two judges (discriminators).** One tells real floods from painted ones, the other does the same for
  normal photos.

Painter and judge train against each other. The judge gets better at finding fakes, so the painter must
paint better ones. We need the second painter only to check the first one, see "cycle loss".
Code: [networks.py](../src/skyrescue/gan/networks.py)

## The losses

A loss is a number that says how wrong a network is. Training makes it smaller.

| loss | weight | question | without it |
| --- | --- | --- | --- |
| GAN loss | 1 | Does the judge believe the fake? | nothing would look like a flood |
| Cycle loss | 10 | Normal to flood and back: is it the first photo again? | the painter could show any flood photo, with another scene |
| Identity loss | 5 | Does a flood photo stay the same if we ask for a flood? | the painter could change colours for no reason |

- **Judge's loss:** a real photo should score 1, a fake 0. We use the squared distance (least squares).
  The painter wants its fake to score 1.
- **Cycle and identity loss** use the plain pixel difference. It gives less blurry pictures than squares.

The losses do **not** show whether the pictures are good. If both sides improve equally, the numbers hardly
move. So a person looks at the grids. Code: [losses.py](../src/skyrescue/gan/losses.py)

## Why it is built this way

**Nearest-neighbour upsampling plus convolution.** The usual transposed convolution can leave a
checkerboard pattern. A classifier could learn the pattern instead of the water.

**A judge for 70x70 pixels.** It gives a score for many small pieces instead of one for the whole photo.
That suits texture such as water, and it needs fewer weights.

**Instance norm.** It evens out each photo alone. That works with one photo per step.

**A pool of 50 old fakes.** Half of the time the judge sees an older fake. It then does not forget earlier
tricks of the painter.

**Pieces for training, whole photos for the results.** Training uses random 192-pixel squares, half of them
mirrored, from the copies with a shorter side of 256. The fakes are made from the whole photo at the same
scale, so nothing is enlarged and made blurry.

**Learning rate.** Constant at 0.0002 for 20,000 steps, then in a straight line down to 0.

## Which photos the GAN sees

- **Floods:** only the 50 in [few_floods_v1.csv](../splits/few_floods_v1.csv).
- **Normals, attempt 1:** 2,360 real train photos, one per near-duplicate group. Train has 2,366 groups with
  a normal photo. We leave out six that also hold a disaster photo. In one of them it is a flood photo outside our 50.
- **Normals, attempt 2:** only those of the 2,360 that a person marked as floodable, see below.

Every photo is opened by `AllowedPhotos` in [data.py](../src/skyrescue/gan/data.py). It stops if a photo is
not on the list, so validation and test photos cannot get in.

## When Colab disconnects

Every 2,000 steps the training saves all networks, optimizers, scalers, both pools, the random states, the
losses and the step. The new file replaces the old one only when it is complete. The learning rate, the
photos and the crops are calculated from the step number. On a processor, a test shows that stopping and
continuing gives exactly the same result. A GPU can differ slightly.

Before the training, the notebook asks for 8 GB of free space, because Drive may keep every replaced file in
the trash. When you continue, everything this attempt has written so far is subtracted, including the
replaced files. At least 1 GB must always be free, except when the training is finished.

## Rules that were fixed before the training

1. **Snapshot:** a person chooses step 20,000, 25,000, 30,000, 35,000 or 40,000 from the grids of 12 train
   photos and writes down why. When fakes exist, the choice is locked.
2. **Fakes:** 318 from different groups, chosen with seed 42. With the 50 real ones that makes 368, as in arm
   B. Nobody removes bad ones by hand.
3. **Review:** 100 random fakes beside their originals. Reject means: no believable flood water, melted or
   impossible buildings, or strong artefacts. **At most 50% rejected: the attempt passes.**
4. **Second and last attempt:** only if the first one fails, and with one change (a second change was added
   later, see [Attempt 2](#attempt-2-the-last-one)). Everything the judges see
   is first changed at random in colour, position and with a covered square. Then they cannot simply learn the
   50 flood photos by heart. If this fails too, we report that.

## Attempt 2, the last one

It has **two** changes:

1. **Augmentation for the judges.** Planned before attempt 1, see rule 4 above.
2. **Only floodable originals.** **Decided after seeing attempt 1**, so this is not part of the first plan.

It is still the last attempt. **We cannot tell which change helped or hurt**, because both come together. The
50 floods, all other settings and the limit of 50% stay the same.

**The list.** `python -m skyrescue.gan.floodable` opens a page on your own computer with 40 allowed normal
train photos at a time. You click those that fit this rule:

> Seen from above or from a height, with streets, houses, fields or trees on fairly flat ground that water
> could cover. Not: only sky, only sea or river, steep mountains, close-ups, night photos.

- The order is random but fixed (seed 42 and a second number). Seed 42 alone would show the 318 parents of
  attempt 1 first, and you have already seen fakes of some of them.
- Picking ends at 400. With 318 to 399 it ends only when all photos were viewed. So nobody can stop at a
  convenient moment.
- The result is `splits/floodable_v1.csv`: paths, hashes, group ids and how many photos were viewed. Commit
  it before the training. It cannot be replaced once attempt 2 has started. Your computer cannot see Kaggle,
  so the training also saves the hash of the list, and every later step stops if the list has changed.

**Where it is used.** Training, grids and the 318 parents. So the grids show other photos than in attempt 1.

**The review question is clearer, the limit is the same:** "Is there land in the fake that now looks covered
by water?" No, unsure or broken means reject. Water that was already in the original does not count.

**Side effects.** With about 400 instead of 2,360 normals, each one is used about 100 times instead of 17.
And easier originals and a clearer question mean that the two reject rates are not strictly comparable.

## Warnings

They never change a result. The limits were fixed before the training.

| warning | limit |
| --- | --- |
| Mode collapse: the fakes all look alike | they differ less than 25% as much as their originals |
| Lazy generator: hardly anything is painted | the average pixel change is below 2% |
| Fakes are blurrier than real floods | median sharpness below half |
| Fakes are noisier than real floods | median noise above double |

The last two matter most. If blur gives a fake away, a classifier can learn "blurry means flood".

## What to keep in mind when reading the result

- Each flood photo is used about 800 times. The judge can learn 50 photos by heart.
- One person makes the review and knows which picture is the fake.
- A warning limit is a simple number. No warning does not mean that the fakes are good.
- Each attempt is trained once, with one seed.
- The person who picks the floodable photos and reviews the fakes has already seen attempt 1.

## How to run it

**Attempt 1** ran with [sprint3_gan_colab.ipynb](../notebooks/sprint3_gan_colab.ipynb) in Google Colab. It
wrote to `MyDrive/SkyRescue/gan/attempt1`.

**Attempt 2:**

1. Pick the photos with `python -m skyrescue.gan.floodable`, then commit and push the list.
2. Run [sprint3_gan_kaggle.ipynb](../notebooks/sprint3_gan_kaggle.ipynb) on Kaggle. Its first cells explain the
   settings, the input and the two sessions. Everything it writes is in one folder:

   ```
   /kaggle/working/
     attempt2.zip          everything from gan/attempt2
     gan/attempt1/         only the copied review.json
     gan/attempt2/         config.json, checkpoint.pt, losses.csv, watch.csv, sessions.json, done,
                           choice.json, synthetic_v1.csv, review_photos.csv, review.json,
                           snapshots/, grids/, fakes/, review_sheets/
   ```

   Kaggle shows your input below `/kaggle/input/`, but the folder names in between differ. The notebook
   searches for `review.json` and `attempt2.zip` and prints where it found them.
3. Unzip `attempt2.zip` beside `attempt1`, then run `python -m skyrescue.gan.report --out GAN`. It needs both
   folders, because the report must also show the attempt that failed.
