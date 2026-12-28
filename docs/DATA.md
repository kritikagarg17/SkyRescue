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
- `data/` and all image and zip files are gitignored. Do not force-add them.

## Files

| File | Committed | Content |
| --- | --- | --- |
| `data/raw/aider/` | no | unzipped dataset |
| `data/interim/inventory.csv` | no | one row per readable image |
| `data/interim/pairs.csv` | no | image pairs at hash distance 0 to 12 |
| `data/interim/pairs_preview.png` | no | example pairs, used to choose the threshold |
| `reports/*.md` | yes | counts and file names, no images |
| `splits/split_v1.csv` | yes | the split, no images |
| `splits/golden_candidates.csv` | yes | validation images to check by hand |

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

Threshold, counts and split sizes: not run yet. They will be in `reports/`.
