"""Choose the few flood photos of Sprint 3: 50 from train, of which the first 20 are the small set.

The list is saved once, so that every run, and later the GAN, sees exactly the same flood photos.

Run with: python -m skyrescue.data.few_floods
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from skyrescue.data.common import (
    FEW_FLOODS_CSV,
    SEED,
    SPLIT_CSV,
    DataError,
    make_parser,
    read_table,
    run_command,
    write_table,
)

FEW_FLOODS = 50


def real_train_floods(split: pd.DataFrame) -> pd.DataFrame:
    """Return the only rows that may be chosen: real flood photos from train."""
    is_real = split["is_synthetic"].str.lower() == "false"
    return split[(split["split"] == "train") & (split["class"] == "flood") & is_real]


def choose_few_floods(split: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Draw 50 groups and one photo from each. Near-copies would add photos but no new scenes.

    The groups come out in random order, so the first 20 are a random choice too.
    """
    floods = real_train_floods(split).sort_values("path")
    groups = sorted(floods["group_id"].unique())
    if len(groups) < FEW_FLOODS:
        raise DataError(f"Train has only {len(groups)} flood groups, but {FEW_FLOODS} are needed.")
    random = np.random.default_rng(seed)
    chosen = []
    for group in random.permutation(groups)[:FEW_FLOODS]:
        photos = floods[floods["group_id"] == group]
        chosen.append(photos.iloc[random.integers(len(photos))])
    table = pd.DataFrame(chosen)[["path", "class", "split", "sha256", "group_id"]]
    table.insert(0, "number", range(1, FEW_FLOODS + 1))
    return table.reset_index(drop=True)


def read_few_floods(root: Path, split: pd.DataFrame) -> pd.DataFrame:
    """Read the saved list, and stop unless it is a correct choice from this split."""
    few = read_table(root / FEW_FLOODS_CSV, made_by="few_floods")
    allowed = real_train_floods(split)
    known = few.merge(allowed, on=["path", "class", "split", "sha256", "group_id"])
    problems = []
    if few["number"].tolist() != [str(number) for number in range(1, FEW_FLOODS + 1)]:
        problems.append(f"the numbers are not 1 to {FEW_FLOODS}")
    if len(known) != len(few):
        problems.append("some rows are not real flood photos from train")
    if few["group_id"].duplicated().any():
        problems.append("a near-duplicate group is used twice")
    if problems:
        raise DataError(f"{FEW_FLOODS_CSV.as_posix()} is wrong: {'; '.join(problems)}.")
    return few


def save_few_floods(root: Path, force: bool = False) -> None:
    """Save the list once. Another list would make finished runs impossible to compare."""
    path = root / FEW_FLOODS_CSV
    if path.exists() and not force:
        raise DataError(
            f"{path} already exists. A new list makes older results impossible to compare. "
            "Use --force if you really want to replace it."
        )
    split = read_table(root / SPLIT_CSV, made_by="split --threshold N")
    write_table(choose_few_floods(split), path)
    read_few_floods(root, split)
    print(f"Done: {FEW_FLOODS} flood photos from train saved in {path}")


def main(argv: list[str] | None = None) -> int:
    parser = make_parser("Choose the few flood photos of Sprint 3.")
    parser.add_argument("--force", action="store_true", help="replace an existing list")
    args = parser.parse_args(argv)
    return run_command(lambda: save_few_floods(args.root, args.force))


if __name__ == "__main__":
    sys.exit(main())
