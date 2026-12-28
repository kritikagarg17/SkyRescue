# Demo calibration

Written by `python -m skyrescue.demo.calibrate`. Do not edit by hand.

Model: B_seed42. All numbers are from the validation photos. The test split is locked until Sprint 4.

## Headline: what to expect from the rule

Cross-fitted: temperature and thresholds were chosen on four fifths of the validation photos and measured on the last fifth, five times. Near-copies always stay together. The plain rule always takes the top class.

|  | our rule | plain rule |
| --- | --- | --- |
| Missed disasters (called NORMAL) | 2.3% | 4.9% |
| Disasters sent to NOT SURE | 4.9% | 0.0% |
| Disasters with an ALERT of the wrong type | 0.3% | 1.0% |
| False alarms (normal photos with an ALERT) | 2.1% | 2.9% |
| Normal photos sent to NOT SURE | 7.3% | 0.0% |
| NOT SURE, all photos | 6.5% | 0.0% |
| Alerts that name the correct class | 95.0% | 92.9% |

Missed disasters: 7 of 306 with our rule, 15 of 306 with the plain rule. One photo changes this share by 0.3%.

### Per class

| class | photos | right | wrong ALERT | called NORMAL | NOT SURE |
| --- | --- | --- | --- | --- | --- |
| collapsed_building | 77 | 92.2% | 1.3% | 2.6% | 3.9% |
| fire | 78 | 91.0% | 0.0% | 2.6% | 6.4% |
| flood | 79 | 91.1% | 0.0% | 3.8% | 5.1% |
| traffic | 72 | 95.8% | 0.0% | 0.0% | 4.2% |
| normal | 657 | 90.6% | 2.1% | - | 7.3% |

Plain rule, for comparison:

| class | photos | right | wrong ALERT | called NORMAL | NOT SURE |
| --- | --- | --- | --- | --- | --- |
| collapsed_building | 77 | 92.2% | 2.6% | 5.2% | 0.0% |
| fire | 78 | 94.9% | 1.3% | 3.8% | 0.0% |
| flood | 79 | 92.4% | 0.0% | 7.6% | 0.0% |
| traffic | 72 | 97.2% | 0.0% | 2.8% | 0.0% |
| normal | 657 | 97.1% | 2.9% | - | 0.0% |

### What the noise check does to clean photos

A photo above the noise limit is never called NORMAL. An ALERT stays an ALERT. This check is already part of our rule in all tables here, and of the choice of t_normal.

- Validation photos above the noise limit: 10 of 963
- Moved from NORMAL to NOT SURE, cross-fitted: 0 (0 normal photos and 0 disasters)
- The same with the final values: 0 (0 normal photos and 0 disasters)

The others above the limit were already ALERT or NOT SURE.

### Why these numbers are still slightly too good

- The best epoch of the model was also chosen on these validation photos.
- The view was chosen on all validation photos, outside of the cross-fitting.

## The view

Chosen: **whole**. The whole photo is used unless its macro-F1 is more than 0.01 below the center view.

| view | macro-F1 |
| --- | --- |
| center | 0.950 |
| whole | 0.943 |

Sprint 1 score of this model with the center view: 0.949. A small difference is normal, because the demo reads the original photos and Sprint 1 read small copies. A large difference would mean that the wrong model file was copied.

## Calibration

Temperature: 1.096. Above 1 means that the model was too sure of itself. Lower is better in this table.

|  | before | after, cross-fitted | after, final value |
| --- | --- | --- | --- |
| log loss | 0.125 | 0.125 | 0.124 |
| expected calibration error, 10 bins | 0.014 | 0.010 | 0.011 |

## Final thresholds

Fitted on all validation photos and used by the demo.

- t_alert: 0.64
- t_normal: 0.88

All limits are met on the photos used to fit.

The final values measured on the same photos. This is too optimistic, so do not quote it:

|  | final values |
| --- | --- |
| Missed disasters (called NORMAL) | 2.0% |
| Disasters sent to NOT SURE | 6.2% |
| Disasters with an ALERT of the wrong type | 0.3% |
| False alarms (normal photos with an ALERT) | 2.0% |
| Normal photos sent to NOT SURE | 6.7% |
| NOT SURE, all photos | 6.5% |
| Alerts that name the correct class | 95.2% |

### Values in each part of the cross-fitting

If they differ a lot, the thresholds depend on a few photos.

| part | temperature | t_alert | t_normal | all limits met |
| --- | --- | --- | --- | --- |
| 1 | 1.12 | 0.52 | 0.91 | yes |
| 2 | 1.08 | 0.66 | 0.83 | yes |
| 3 | 1.09 | 0.64 | 0.91 | yes |
| 4 | 1.05 | 0.56 | 0.89 | yes |
| 5 | 1.13 | 0.65 | 0.90 | yes |

## Photo quality limits

From the training photos: percentile 1 for sharpness, brightness and contrast, percentile 99 for noise. Beyond a limit the photo gets a warning. Only the noise limit also changes a status: NORMAL becomes NOT SURE.

| measurement | warning if | limit |
| --- | --- | --- |
| sharpness | below | 24.9 |
| brightness | below | 18.1 |
| contrast | below | 16.7 |
| noise | above | 9.4 |
