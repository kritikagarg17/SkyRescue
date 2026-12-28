# Baseline summary

Written by `python -m skyrescue.train.report`. Do not edit by hand.

All numbers are from the validation split. The test split is locked until Sprint 4.

## Warnings

None.

## Results per arm

Mean over the seeds, with the smallest and largest value in brackets.

| arm | runs | macro-F1 | mean recall | flood recall | false-alarm rate |
| --- | --- | --- | --- | --- | --- |
| A | 3 of 3 | 0.947 (0.928 to 0.957) | 0.951 (0.933 to 0.968) | 0.928 (0.911 to 0.962) | 0.025 (0.015 to 0.032) |
| B | 3 of 3 | 0.946 (0.943 to 0.949) | 0.943 (0.932 to 0.958) | 0.937 (0.924 to 0.949) | 0.021 (0.014 to 0.030) |
| always normal | - | 0.162 | 0.200 | 0.000 | 0.000 |

- Arm A: resize and center crop. Arm B: random augmentation. Nothing else differs.
- Always normal: a rule that never looks at the photo.
- False-alarm rate: normal photos predicted as any disaster. Lower is better.
- One flood photo changes flood recall by 1/79 = 0.013, so do not trust smaller differences.
- If the ranges of two arms overlap, this experiment does not show a clear winner.
- The best epoch was chosen on these same photos, so the scores are a little too good.

## Results per class

### Arm A

Mean over 3 run(s).

| class | precision | recall | F1 | images |
| --- | --- | --- | --- | --- |
| collapsed_building | 0.908 | 0.918 | 0.912 | 77 |
| fire | 0.991 | 0.979 | 0.985 | 78 |
| flood | 0.936 | 0.928 | 0.932 | 79 |
| traffic | 0.900 | 0.954 | 0.926 | 72 |
| normal | 0.980 | 0.975 | 0.977 | 657 |

![Confusion matrix of arm A](figures/confusion_A.png)

### Arm B

Mean over 3 run(s).

| class | precision | recall | F1 | images |
| --- | --- | --- | --- | --- |
| collapsed_building | 0.937 | 0.892 | 0.912 | 77 |
| fire | 0.991 | 0.962 | 0.976 | 78 |
| flood | 0.978 | 0.937 | 0.957 | 79 |
| traffic | 0.877 | 0.944 | 0.909 | 72 |
| normal | 0.974 | 0.979 | 0.976 | 657 |

![Confusion matrix of arm B](figures/confusion_B.png)

### Always normal

Precision is undefined for a class that is never predicted. It is counted as 0.

| class | precision | recall | F1 | images |
| --- | --- | --- | --- | --- |
| collapsed_building | 0.000 | 0.000 | 0.000 | 77 |
| fire | 0.000 | 0.000 | 0.000 | 78 |
| flood | 0.000 | 0.000 | 0.000 | 79 |
| traffic | 0.000 | 0.000 | 0.000 | 72 |
| normal | 0.682 | 1.000 | 0.811 | 657 |

## Learning curves

![Learning curves](figures/learning_curves.png)

Do not compare the height of train and validation loss: training draws all classes equally often, validation keeps the real shares. Compare their direction.

## Most confident mistakes

The 20 photos with the most confident wrong prediction. Each photo is listed once.

| photo | true class | predicted | confidence | run | runs that got it wrong |
| --- | --- | --- | --- | --- | --- |
| data/raw/aider/AIDER/normal/normal_image2761.jpg | normal | traffic | 1.000 | B_seed42 | 3 of 6 |
| data/raw/aider/AIDER/collapsed_building/collapsed_building_image0063.jpg | collapsed_building | normal | 1.000 | B_seed44 | 5 of 6 |
| data/raw/aider/AIDER/normal/normal_image2512.jpg | normal | traffic | 1.000 | B_seed42 | 3 of 6 |
| data/raw/aider/AIDER/normal/normal_image2463.jpg | normal | traffic | 1.000 | A_seed42 | 4 of 6 |
| data/raw/aider/AIDER/collapsed_building/collapsed_building_image0386.jpg | collapsed_building | normal | 1.000 | B_seed44 | 3 of 6 |
| data/raw/aider/AIDER/flooded_areas/flood_image0293.jpg | flood | normal | 0.999 | B_seed43 | 3 of 6 |
| data/raw/aider/AIDER/normal/normal_image1980.jpg | normal | traffic | 0.999 | A_seed43 | 5 of 6 |
| data/raw/aider/AIDER/flooded_areas/flood_image0379.jpg | flood | normal | 0.999 | B_seed42 | 4 of 6 |
| data/raw/aider/AIDER/collapsed_building/collapsed_building_image0135.jpg | collapsed_building | normal | 0.999 | B_seed44 | 6 of 6 |
| data/raw/aider/AIDER/normal/normal_image2157.jpg | normal | collapsed_building | 0.999 | B_seed44 | 6 of 6 |
| data/raw/aider/AIDER/traffic_incident/traffic_incident_image0033.jpg | traffic | normal | 0.999 | B_seed44 | 4 of 6 |
| data/raw/aider/AIDER/normal/normal_image1730.jpg | normal | collapsed_building | 0.999 | A_seed43 | 4 of 6 |
| data/raw/aider/AIDER/collapsed_building/collapsed_building_image0318.jpg | collapsed_building | normal | 0.997 | B_seed44 | 1 of 6 |
| data/raw/aider/AIDER/normal/normal_image2393.jpg | normal | traffic | 0.994 | B_seed44 | 3 of 6 |
| data/raw/aider/AIDER/collapsed_building/collapsed_building_image0106.jpg | collapsed_building | normal | 0.994 | B_seed44 | 1 of 6 |
| data/raw/aider/AIDER/collapsed_building/collapsed_building_image0483.jpg | collapsed_building | normal | 0.991 | B_seed44 | 2 of 6 |
| data/raw/aider/AIDER/fire/fire_image0086.jpg | fire | traffic | 0.989 | B_seed44 | 2 of 6 |
| data/raw/aider/AIDER/collapsed_building/collapsed_building_image0485.jpg | collapsed_building | normal | 0.987 | B_seed44 | 2 of 6 |
| data/raw/aider/AIDER/collapsed_building/collapsed_building_image0473.jpg | collapsed_building | fire | 0.985 | A_seed44 | 1 of 6 |
| data/raw/aider/AIDER/flooded_areas/flood_image0441.jpg | flood | normal | 0.985 | A_seed42 | 6 of 6 |

## Runs

| run | best epoch | epochs | commit | Python | torch | torchvision | GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_seed42 | 8 | 12 | 307a34bc55ce62bc735edf3504a28ce415930902 | 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | Tesla T4 |
| A_seed43 | 3 | 7 | 307a34bc55ce62bc735edf3504a28ce415930902 | 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | Tesla T4 |
| A_seed44 | 6 | 10 | 307a34bc55ce62bc735edf3504a28ce415930902 | 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | Tesla T4 |
| B_seed42 | 6 | 10 | 307a34bc55ce62bc735edf3504a28ce415930902 | 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | Tesla T4 |
| B_seed43 | 4 | 8 | 307a34bc55ce62bc735edf3504a28ce415930902 | 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | Tesla T4 |
| B_seed44 | 9 | 13 | 307a34bc55ce62bc735edf3504a28ce415930902 | 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | Tesla T4 |
