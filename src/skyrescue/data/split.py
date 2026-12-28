"""Divide the images into train, val and test without leaking near-copies between them.

Run with: python -m skyrescue.data.split --threshold N
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from skyrescue.data.common import (
    CLASSES,
    GOLDEN_CSV,
    INVENTORY_CSV,
    PAIRS_CSV,
    SEED,
    SPLIT_CSV,
    SPLIT_REPORT,
    SPLIT_SHARES,
    DataError,
    make_parser,
    markdown_table,
    read_table,
    run_command,
    write_table,
    write_text,
)
from skyrescue.data.inspect import MAX_DISTANCE

# 20 folds of 5% each: 14 + 3 + 3 gives 70/15/15.
FOLDS = 20
TRAIN_FOLDS = 14
VAL_FOLDS = 3
LARGE_GROUP = 50
GOLDEN_PER_CLASS = 10


def remove_exact_duplicates(inventory: pd.DataFrame) -> tuple[pd.DataFrame, list[list[str]]]:
    """Remove byte-identical copies and return the kept rows plus a log of the removed ones.

    Copies in one class: keep the first. Copies in different classes: at least
    one label must be wrong and we cannot know which, so remove them all.
    """
    removed = []
    for _, copies in inventory.groupby("sha256"):
        if len(copies) == 1:
            continue
        if copies["class"].nunique() > 1:
            to_remove, reason = copies, "same file in different classes"
        else:
            to_remove, reason = copies.iloc[1:], f"copy of {copies.iloc[0]['path']}"
        removed += [[row["path"], row["class"], reason] for _, row in to_remove.iterrows()]
    removed.sort()
    removed_paths = [row[0] for row in removed]
    kept = inventory[~inventory["path"].isin(removed_paths)].reset_index(drop=True)
    return kept, removed


def assign_groups(paths: list[str], pairs: pd.DataFrame) -> list[str]:
    """Give images linked by near-duplicate pairs the same group id (connected components).

    If A is close to B and B is close to C, all three share a group even when A
    and C are not close. Video frames form such chains. The method is union-find:
    every image points to a parent, and joining two groups connects their tops.
    """
    parent = {path: path for path in paths}

    def find_top(path: str) -> str:
        while parent[path] != path:
            parent[path] = parent[parent[path]]  # shorten the chain for later lookups
            path = parent[path]
        return path

    for path_a, path_b in zip(pairs["path_a"], pairs["path_b"], strict=True):
        parent[find_top(path_b)] = find_top(path_a)

    names = {}
    for path in paths:
        names.setdefault(find_top(path), f"g{len(names):05d}")
    return [names[find_top(path)] for path in paths]


def check_enough_groups(images: pd.DataFrame) -> None:
    """Stop if a class has fewer groups than folds.

    Groups are counted, not images: a group cannot be divided between folds, so
    100 images in 3 groups can reach only 3 folds.
    """
    counts = images.groupby("class")["group_id"].nunique()
    too_few = [f"{name}: {counts.get(name, 0)}" for name in CLASSES if counts.get(name, 0) < FOLDS]
    if too_few:
        raise DataError(
            f"Every class needs at least {FOLDS} near-duplicate groups, one per fold, because a "
            f"group cannot be divided between folds. Too few groups in: {', '.join(too_few)}. "
            "A lower --threshold gives more, smaller groups."
        )


def assign_splits(images: pd.DataFrame) -> list[str]:
    """Put whole groups into 20 folds with similar class shares, then join folds into splits."""
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    splits = [""] * len(images)
    for fold, (_, rows) in enumerate(folds.split(images, images["class"], images["group_id"])):
        if fold < TRAIN_FOLDS:
            name = "train"
        elif fold < TRAIN_FOLDS + VAL_FOLDS:
            name = "val"
        else:
            name = "test"
        for row in rows:
            splits[row] = name
    return splits


def pick_golden(split: pd.DataFrame) -> pd.DataFrame:
    """Pick validation images for a person to check by hand.

    Never from test: looking at test images while building would make the final
    test result too optimistic. One image per group, so the ten differ.
    """
    shuffled = split[split["split"] == "val"].sample(frac=1, random_state=SEED)
    used_groups = set()
    chosen = []
    for class_name in CLASSES:
        candidates = shuffled[
            (shuffled["class"] == class_name) & ~shuffled["group_id"].isin(used_groups)
        ]
        picked = candidates.drop_duplicates("group_id").head(GOLDEN_PER_CLASS)
        used_groups.update(picked["group_id"])
        chosen.append(picked)
    golden = pd.concat(chosen)[["path", "class", "split", "sha256", "group_id"]]
    return golden.assign(checked="")


def find_warnings(split: pd.DataFrame, golden: pd.DataFrame) -> list[str]:
    """Collect things that do not stop the split but that a person should look at."""
    warnings = []
    sizes = split["group_id"].value_counts()
    large = sizes[sizes > LARGE_GROUP]
    if len(large):
        warnings.append(
            f"{len(large)} group(s) have more than {LARGE_GROUP} images (largest: {large.max()}). "
            "The threshold may be too loose."
        )
    golden_counts = golden["class"].value_counts()
    for name in CLASSES:
        if golden_counts.get(name, 0) < GOLDEN_PER_CLASS:
            warnings.append(
                f"Only {golden_counts.get(name, 0)} golden candidates for {name}: "
                "validation has too few separate groups."
            )
    return warnings


def build_report(
    split: pd.DataFrame,
    removed: list[list[str]],
    conflicts: pd.DataFrame,
    warnings: list[str],
    threshold: int,
) -> str:
    """Record what the split looks like and what was left out."""
    counts = pd.crosstab(split["class"], split["split"])
    counts = counts.reindex(index=CLASSES, columns=list(SPLIT_SHARES), fill_value=0)
    counts.loc["**total**"] = counts.sum()
    count_rows = []
    for name, row in counts.iterrows():
        cells = [f"{n} ({n / row.sum():.1%})" for n in row]
        count_rows.append([name, *cells, row.sum()])

    groups = split.groupby("group_id").agg(
        images=("path", "size"),
        classes=("class", lambda names: ", ".join(sorted(set(names)))),
        split=("split", "first"),
    )
    largest = groups.sort_values("images", ascending=False, kind="stable").head(10)
    groups_per_class = split.groupby("class")["group_id"].nunique()

    sections = [
        "# Split summary",
        "Written by `python -m skyrescue.data.split`. Do not edit by hand.",
        f"Threshold: {threshold}. Seed: {SEED}.",
        "## Warnings",
        "\n".join(f"- {warning}" for warning in warnings) or "None.",
        "## Images per class per split",
        markdown_table(["class", *SPLIT_SHARES, "total"], count_rows),
        "## Groups",
        f"{len(groups)} groups, {(groups['images'] > 1).sum()} of them with more than one image.",
        "A group with two classes counts for both.",
        markdown_table(["class", "groups"], [[name, groups_per_class[name]] for name in CLASSES]),
        "## Largest groups",
        markdown_table(
            ["group", "images", "classes", "split"], [list(row) for row in largest.itertuples()]
        ),
        "## Class conflicts between near-duplicates",
        "Kept, and always in the same split. Please check these labels.",
        markdown_table(
            ["image A", "class A", "image B", "class B", "distance"],
            conflicts[["path_a", "class_a", "path_b", "class_b", "distance"]].values.tolist(),
        ),
        "## Removed files",
        f"{len(removed)} exact duplicates removed.",
        markdown_table(["path", "class", "reason"], removed),
    ]
    return "\n\n".join(sections) + "\n"


def split_dataset(root: Path, threshold: int, force: bool = False) -> None:
    """Build the split from the inspect results. The images themselves are not read."""
    if not 0 <= threshold <= MAX_DISTANCE:
        raise DataError(f"--threshold must be 0 to {MAX_DISTANCE}: larger distances are not saved.")
    existing = [str(path) for path in (SPLIT_CSV, GOLDEN_CSV) if (root / path).exists()]
    if existing and not force:
        raise DataError(
            f"Already exists: {', '.join(existing)}. Changing the split makes older results "
            "impossible to compare. Use --force if you really want to replace it."
        )

    inventory = read_table(root / INVENTORY_CSV, made_by="inspect")
    inventory = inventory.sort_values("path").reset_index(drop=True)
    pairs = read_table(root / PAIRS_CSV, made_by="inspect")
    if not set(pairs["path_a"]).union(pairs["path_b"]) <= set(inventory["path"]):
        raise DataError("pairs.csv and inventory.csv do not belong together. Run inspect again.")

    images, removed = remove_exact_duplicates(inventory)
    close = pairs[
        (pairs["distance"].astype(int) <= threshold)
        & pairs["path_a"].isin(images["path"])
        & pairs["path_b"].isin(images["path"])
    ]
    images["group_id"] = assign_groups(images["path"].tolist(), close)
    check_enough_groups(images)
    images["split"] = assign_splits(images)
    images["is_synthetic"] = "false"
    images["parent_image"] = ""
    columns = [
        "path", "class", "source", "split", "sha256", "group_id", "is_synthetic", "parent_image",
    ]  # fmt: skip
    split = images[columns]

    golden = pick_golden(split)
    conflicts = close[close["class_a"] != close["class_b"]]
    warnings = find_warnings(split, golden)
    write_table(split, root / SPLIT_CSV)
    write_table(golden, root / GOLDEN_CSV)
    write_text(build_report(split, removed, conflicts, warnings, threshold), root / SPLIT_REPORT)

    for warning in warnings:
        print(f"WARNING: {warning}")
    mixed_copies = [row for row in removed if row[2] == "same file in different classes"]
    if mixed_copies:
        print(f"Excluded {len(mixed_copies)} identical files that appear in different classes:")
        for path, class_name, _ in mixed_copies:
            print(f"  {path} ({class_name})")
    print(f"Done: {len(split)} images split, {len(removed)} removed, {len(conflicts)} conflicts.")
    print(f"Report: {root / SPLIT_REPORT}")
    print("Next: python -m skyrescue.data.verify")


def main(argv: list[str] | None = None) -> int:
    parser = make_parser("Split the dataset into train, val and test.")
    parser.add_argument(
        "--threshold",
        type=int,
        required=True,
        help=f"largest hash distance (0-{MAX_DISTANCE}) that still counts as a near-duplicate",
    )
    parser.add_argument("--force", action="store_true", help="replace an existing split")
    args = parser.parse_args(argv)
    return run_command(lambda: split_dataset(args.root, args.threshold, args.force))


if __name__ == "__main__":
    sys.exit(main())
