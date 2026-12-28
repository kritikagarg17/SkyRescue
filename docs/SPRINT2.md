# Sprint 2: the photo and video demo

This is a learning project and not for real emergencies. It recognises disasters that are visible in
aerial photos. It does not predict them.

## Results

All numbers are from the validation photos and from the finished rule, with the noise check. The full
reports are [demo_calibration.md](../reports/demo_calibration.md) and
[demo_robustness.md](../reports/demo_robustness.md).

**Headline, cross-fitted** (measured on photos that did not help to choose the thresholds):

| | our rule | always take the top class |
| --- | --- | --- |
| missed disasters (called NORMAL) | 2.3% (7 of 306) | 4.9% (15 of 306) |
| disasters sent to NOT SURE | 4.9% | 0.0% |
| false alarms | 2.1% | 2.9% |
| normal photos sent to NOT SURE | 7.3% | 0.0% |
| alerts that name the correct class | 95.0% | 92.9% |

So the rule misses about half as many disasters. The price is that 6.5% of all photos are NOT SURE.
The goal of at most 2% missed disasters was just not reached in the cross-fitted numbers.

On clean photos the noise check changed no answer: 10 of 963 validation photos are above the limit, and
all of them were already ALERT or NOT SURE.

- View: whole. Macro-F1 0.943, against 0.950 for center.
- Temperature 1.096: the model was only slightly too sure. The calibration error went from 0.014 to
  0.010, cross-fitted.
- Final thresholds: `t_alert` 0.64 and `t_normal` 0.88.

**Damaged photos** (final rule, so the clean row is a little too good):

| condition | macro-F1 | missed disasters | NOT SURE | false alarms |
| --- | --- | --- | --- | --- |
| clean | 0.943 | 2.0% (6 of 306) | 6.5% | 2.0% |
| blur | 0.804 | 4.9% (15 of 306) | 17.5% | 1.8% |
| dark | 0.887 | 5.2% (16 of 306) | 10.3% | 1.8% |
| haze | 0.861 | 5.2% (16 of 306) | 11.1% | 1.5% |
| noise, before the noise check | 0.579 | 39.9% (122 of 306) | 11.2% | 0.0% |
| noise, with the noise check | 0.579 | 0.0% (0 of 306) | **89.7%** | 0.0% |

With noise, no disaster is called NORMAL any more, but almost every photo is NOT SURE. The demo is now
honest about noisy photos. It is not good at them.

**Golden set.** You checked the labels of all 69 photos: 63 ok, 2 bad and 4 unsure. The labels in the
split were not changed. The demo said ALERT for 44 of them, NORMAL for 14 and NOT SURE for 11. This is
the saved starting point for later comparisons and not an accuracy, because 20 photos were chosen for
being wrong. Files: [golden_checked.csv](../splits/golden_checked.csv) and
[golden_results.csv](../reports/golden_results.csv).

**Three video clips from Pexels.** This is a working check and not an accuracy result.

| clip | what the demo said |
| --- | --- |
| flood | the right alert |
| fire | the right alert |
| calm river, no flood | no false flood alert, but PLEASE CHECK for most of the clip |

In the river clip many frames were NOT SURE although "normal" was the top class, for example with 0.73
and 0.81. That is below `t_normal`, which is 0.88. So calm water can make the demo unsure. This is a
known limit. No threshold was changed because of it: one clip is no reason, and the thresholds are
chosen on validation photos only.

## The noise check

With noise, the model called 122 of 306 disasters NORMAL. The blur check could not warn, because noise
looks like many tiny edges and makes a photo seem extra sharp. So there is now a noise check. A photo
above the limit is never called NORMAL: it becomes NOT SURE, with a warning. An ALERT stays an ALERT.
It is the only quality check that changes a status.

What to say honestly about it:

- **It was added after seeing the noise result.** So the new noise number shows whether the repair
  works on the problem it was made for. It is not independent evidence. Other kinds of noise, for
  example from a real night camera, were never tested.
- The limit is the 99th percentile of the training photos. It was not chosen with the robustness
  results, and the noise strength in that test was not changed.
- It repairs the decision and not the model. The model still does not understand noisy photos, so
  macro-F1 with noise stays as it was. Most photos are now NOT SURE instead of wrong.
- Fine texture, such as leaves or rubble, also counts as some noise. So a few clean photos become NOT
  SURE too, and noise below the limit is not caught. Both reports show how many photos are above it.

## Which model, and why

The demo uses `B_seed42`. Arms A and B tied on macro-F1. B varied less between the seeds, and seed 42
was its best run on validation. This does **not** mean that B is better than A.

## One predictor for everything

Calibration, robustness, golden set, photo mode and video mode all use the same code. So the numbers
in the reports describe exactly what the demo does. Code:
[predictor.py](../src/skyrescue/demo/predictor.py)

The model can look at a photo in two ways. In both, the shorter side is first made 256 pixels.

- **center**: the 224 pixel square in the middle, as in training. It misses what is at the edge.
- **whole**: the whole photo. ResNet-18 can do this because its last step averages over all
  positions. If a photo is longer than 2:1, its ends are cut off.

`calibrate` uses "whole", unless its macro-F1 is more than 0.01 lower. It reads the original photos
and not the copies in `data/processed`, because the demo also gets originals.

**Colours.** OpenCV gives blue, green, red. The model learned red, green, blue. A mix-up causes no
error, only wrong answers. The order is changed in one place:
[colours.py](../src/skyrescue/demo/colours.py)

## The ideas in simple words

**Calibration.** A model can say "99% sure" and be right only 90% of the time. We divide its raw
scores by one number, the temperature, before they become percentages. A temperature above 1 makes the
model less sure. The order of the classes never changes, so the top class stays the same. We pick the
temperature with the lowest log loss, which punishes being sure and wrong. Expected calibration error
says how many points confidence and reality are apart on average. Code: `fit_temperature` and
`calibration_error` in [rules.py](../src/skyrescue/demo/rules.py)

**Thresholds.** A missed disaster is worse than a false alarm, but false alarms cost trust. So there
are three answers. ALERT: the top class is a disaster and sure enough. NORMAL: the top class is normal
and sure enough. NOT SURE: everything else, with the two most likely classes.

- `t_alert` is the smallest value at which at least 95% of the alerts name the correct class.
- `t_normal` is the smallest value at which at most 2% of the disasters are called NORMAL, while at
  most 10% of the normal photos become NOT SURE. If both are impossible, the 10% limit is kept.

Code: `choose_t_alert` and `choose_t_normal` in [rules.py](../src/skyrescue/demo/rules.py)

**Cross-fitting.** If we choose thresholds on some photos and measure on the same photos, the result
is too good. So we choose on four fifths and measure on the last fifth, five times. Near-copies stay
together. These are the numbers to quote. They are still slightly too good, because the best epoch and
the view were chosen on validation too. Code: `cross_fit` in
[calibrate.py](../src/skyrescue/demo/calibrate.py)

**Blur detection.** The Laplacian reacts to edges. A sharp photo has strong edges next to calm areas,
so the values spread widely. In a blurred photo they are all close to 0. We measure the spread
(variance). Dark photos have a low average brightness, and pale photos a low standard deviation. A
photo below 99% of the training photos gets a warning. The warning never changes the class, because
smoke, fog and snow are soft by nature. Only the noise check changes a status. Code: [quality.py](../src/skyrescue/demo/quality.py)

**Noise estimate.** Immerkaer's method uses a small filter that gives 0 on flat areas, smooth ramps and
straight edges. What is left is mostly noise. The average size of these answers, times a fixed factor,
is the standard deviation of the noise. Code: `estimate_noise` in
[quality.py](../src/skyrescue/demo/quality.py), and the rule in `decide` in
[rules.py](../src/skyrescue/demo/rules.py)

**Grad-CAM.** The last block of the network makes 512 small maps, each reacting to some pattern. The
gradient says how much each map pushes the score of a class up. We add the maps with these weights and
lay the result over the photo. Red had the most influence. The maps are coarse, one cell per 32
pixels, so this is not an exact outline. It is also no proof: the model can look at the right place
for a wrong reason. A white border marks the part the model saw, if that was not the whole photo.
Code: [gradcam.py](../src/skyrescue/demo/gradcam.py)

**The 4-of-5 rule.** We check one video frame per second. One wrong frame should not raise an alarm,
and one missed frame should not end it. So an alert needs 4 of the last 5 checked frames to be ALERT
for the same class. It starts at the first agreeing frame and ends when this is no longer true. If 4
of 5 are ALERT or NOT SURE in any mix, the time is marked "please check". Two overlapping events of
the same kind are joined into one. Code: [events.py](../src/skyrescue/demo/events.py)

**Short clips.** A clip under 5 seconds is sampled faster, to get 5 frames. With fewer than 4 readable
frames there can never be an alert. Then every frame is still listed, and one ALERT or NOT SURE frame
is enough for "please check". Code: `check_short_clip` in
[events.py](../src/skyrescue/demo/events.py)

**Video files.** The time stamp of each frame is used first, because the frame rate in the file can be
wrong. Phone videos are turned the right way up. The annotated copy is H.264, which browsers can play.
If it cannot be made, the events and key frames are still shown. Code:
[video.py](../src/skyrescue/demo/video.py)

**Robustness.** The finished rule is tested on blurred, dark, hazy and noisy copies of the validation
photos, one fixed strength each. Nothing is tuned on the result. Code:
[robustness.py](../src/skyrescue/demo/robustness.py)

**Golden set.** 69 validation photos: 50 candidates and the 20 most confident mistakes of Sprint 1,
one of which is in both lists. You check their labels once. After a change, `golden run` lists every
photo with a different answer. It does not measure accuracy, because 20 photos were chosen for being
wrong. Code: [golden.py](../src/skyrescue/demo/golden.py)

## What the demo cannot do

- It always chooses one of five classes. A photo of a cat also gets an answer, maybe a confident one.
- It judges each photo or frame as a whole. It does not say where, how large or how dangerous.
- "No alert" does not mean safe.
- Calm water can make it unsure, see the river clip above.
- Some dataset photos carry stock-photo watermarks. If they are more common in one class, the model may
  have learned the watermark instead of the disaster (a shortcut). This is not measured. A heatmap that
  is red on a watermark would be a hint.
- Calibration holds for photos like the ones in AIDER. For other cameras, places or video frames the
  percentages can be wrong.
- The model was trained on photos and never on video frames. How well it works on real drone videos
  is not measured. Three clips were tried, which is far too few to say.
