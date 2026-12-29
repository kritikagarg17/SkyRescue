# Data

## Source

- Dataset: AIDER (Aerial Image Dataset for Emergency Response Applications), v1.0
- Author: Christos Kyrkou
- DOI: [10.5281/zenodo.3888300](https://doi.org/10.5281/zenodo.3888300)
- File: `https://zenodo.org/records/3888300/files/AIDER.zip?download=1`
- Size: about 275.7 MB
- MD5: `1ad4eb02ed156e8dfa19986ff382e58b`

## Citation

> Christos Kyrkou. AIDER: Aerial Image Dataset for Emergency Response Applications, v1.0.
> Zenodo. https://doi.org/10.5281/zenodo.3888300

## Licence: we follow the stricter reading

The published signals conflict:

- Zenodo shows CC BY 4.0, plus an IEEE notice.
- The author's GitHub page says non-commercial, academic use.

Rules for this project:

- Academic use only.
- Never commit or republish any dataset image. That includes previews and example pictures.
- Some photos carry stock-photo watermarks, so other people may own the rights. This is one more reason
  never to publish them. It is also a possible shortcut for the model, see [SPRINT2.md](SPRINT2.md).
- Synthetic flood photos, training grids and review sheets are made from dataset photos. The same rule
  counts for them: they stay in Drive or `data/`. Public examples come from own or openly licensed photos.
- `data/` and all image and zip files are gitignored. Do not force-add them.

## Files

| File | Committed | Content |
| --- | --- | --- |
| `data/raw/aider/` | no | unzipped dataset |
| `data/interim/inventory.csv` | no | one row per readable image |
| `data/interim/pairs.csv` | no | image pairs at hash distance 0 to 12 |
| `data/interim/pairs_preview.png` | no | example pairs, used to choose the threshold |
| `data/interim/golden_sheet_*.png` | no | numbered golden photos, used to check their labels |
| `data/processed/` | no | small copies for training, shorter side 256 pixels |
| `data/processed/gan/` | no | synthetic flood photos, made from dataset photos |
| `splits/synthetic_v1.csv` | after a passed review | paths, hashes and parents of the synthetic photos, no images |
| `reports/*.md` | yes | counts and file names, no images |
| `reports/figures/*.png` | yes | charts only, never photos |
| `splits/split_v1.csv` | yes | the split, no images |
| `splits/few_floods_v1.csv` | yes | the 50 flood photos from train for Sprint 3, no images |
| `splits/floodable_v1.csv` | yes, once picked | normal train photos that could flood, for GAN attempt 2, no images |
| `splits/golden_candidates.csv` | yes | validation images to check by hand |
| `splits/golden_checked.csv` | yes | the judgement for each golden photo, no images |

## How the data is cleaned and split

- **Folder to class:** by keyword in the name of the folder that holds the images. A folder that
  matches no class, or more than one, stops the command.
- **Exact duplicates:** same sha256. In one class, one copy is kept. In different classes, all are
  removed, because we cannot know which label is right.
- **Near-duplicates:** perceptual hash (64 bits). The distance is the number of different bits,
  using the smaller of the normal and the mirrored comparison.
- **Groups:** images linked by pairs at or below the threshold, including through a chain. A group
  always stays in one split.
- **Minimum:** every class needs at least 20 groups, because the split uses 20 folds.
- **Test images** are never used as golden candidates.

## Results

From [inventory_summary.md](../reports/inventory_summary.md) and
[split_summary.md](../reports/split_summary.md).

- 6,433 readable images, 0 broken.
- 4 files removed: 2 pairs of identical files that were in both `normal` and `traffic`.
- 6,429 images in the split, in 5,408 groups. 387 groups have more than one image; the largest has 32.

| class | train | val | test | total |
| --- | --- | --- | --- | --- |
| collapsed_building | 357 | 77 | 77 | 511 |
| fire | 365 | 78 | 78 | 521 |
| flood | 368 | 79 | 79 | 526 |
| traffic | 339 | 72 | 72 | 483 |
| normal | 3074 | 657 | 657 | 4388 |
| **total** | 4503 | 963 | 963 | 6429 |

### Why threshold 10

At distance 10 the preview still showed true near-copies: a flood, a crash and a fire. Leaking such
copies between splits is worse than grouping some unrelated photos, because a leak makes the score
too good, while a group that is too large only keeps some photos together.

A few near-copies above distance 10 may remain in different splits.

### Near-duplicate pairs with different classes

The split report lists 10 such pairs. What was checked by hand:

- 9 of the 10 were seen in the preview picture. They were clearly different scenes that only look
  alike to the hash, so their labels were kept.
- The 10th was not in the preview and has not been checked.
