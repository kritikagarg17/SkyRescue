# Split summary

Written by `python -m skyrescue.data.split`. Do not edit by hand.

Threshold: 10. Seed: 42.

## Warnings

None.

## Images per class per split

| class | train | val | test | total |
| --- | --- | --- | --- | --- |
| collapsed_building | 357 (69.9%) | 77 (15.1%) | 77 (15.1%) | 511 |
| fire | 365 (70.1%) | 78 (15.0%) | 78 (15.0%) | 521 |
| flood | 368 (70.0%) | 79 (15.0%) | 79 (15.0%) | 526 |
| traffic | 339 (70.2%) | 72 (14.9%) | 72 (14.9%) | 483 |
| normal | 3074 (70.1%) | 657 (15.0%) | 657 (15.0%) | 4388 |
| **total** | 4503 (70.0%) | 963 (15.0%) | 963 (15.0%) | 6429 |

## Groups

5408 groups, 387 of them with more than one image.

A group with two classes counts for both.

| class | groups |
| --- | --- |
| collapsed_building | 510 |
| fire | 518 |
| flood | 524 |
| traffic | 482 |
| normal | 3383 |

## Largest groups

| group | images | classes | split |
| --- | --- | --- | --- |
| g04413 | 32 | normal | train |
| g02470 | 30 | normal | train |
| g02121 | 25 | normal | train |
| g04353 | 20 | normal | train |
| g04354 | 15 | normal | test |
| g02437 | 14 | normal | test |
| g01730 | 12 | normal | train |
| g02099 | 12 | normal | test |
| g02172 | 12 | normal | train |
| g04429 | 12 | normal | train |

## Class conflicts between near-duplicates

Kept, and always in the same split. Please check these labels.

| image A | class A | image B | class B | distance |
| --- | --- | --- | --- | --- |
| data/raw/aider/AIDER/collapsed_building/collapsed_building_image0272.jpg | collapsed_building | data/raw/aider/AIDER/normal/normal_image2979.jpg | normal | 10 |
| data/raw/aider/AIDER/fire/fire_image0044.jpg | fire | data/raw/aider/AIDER/normal/normal_image2972.jpg | normal | 8 |
| data/raw/aider/AIDER/fire/fire_image0044.jpg | fire | data/raw/aider/AIDER/normal/normal_image2973.jpg | normal | 8 |
| data/raw/aider/AIDER/fire/fire_image0165.jpg | fire | data/raw/aider/AIDER/normal/normal_image0336.jpg | normal | 10 |
| data/raw/aider/AIDER/fire/fire_image0284.jpg | fire | data/raw/aider/AIDER/normal/normal_image0579.jpg | normal | 10 |
| data/raw/aider/AIDER/fire/fire_image0485.jpg | fire | data/raw/aider/AIDER/normal/normal_image0498.jpg | normal | 10 |
| data/raw/aider/AIDER/flooded_areas/flood_image0346.jpg | flood | data/raw/aider/AIDER/normal/normal_image4003.jpg | normal | 10 |
| data/raw/aider/AIDER/flooded_areas/flood_image0424.jpg | flood | data/raw/aider/AIDER/normal/normal_image0406.jpg | normal | 10 |
| data/raw/aider/AIDER/flooded_areas/flood_image0503.jpg | flood | data/raw/aider/AIDER/normal/normal_image3942.jpg | normal | 10 |
| data/raw/aider/AIDER/normal/normal_image0502.jpg | normal | data/raw/aider/AIDER/traffic_incident/traffic_incident_image0457.jpg | traffic | 10 |

## Removed files

4 exact duplicates removed.

| path | class | reason |
| --- | --- | --- |
| data/raw/aider/AIDER/normal/normal_image2148.jpg | normal | same file in different classes |
| data/raw/aider/AIDER/normal/normal_image2334.jpg | normal | same file in different classes |
| data/raw/aider/AIDER/traffic_incident/traffic_incident_image0119.jpg | traffic | same file in different classes |
| data/raw/aider/AIDER/traffic_incident/traffic_incident_image0411.jpg | traffic | same file in different classes |
