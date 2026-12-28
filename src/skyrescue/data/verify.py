"""Check the saved split independently of the code that made it.

Run with: python -m skyrescue.data.verify
"""

import sys
from pathlib import Path

import pandas as pd

from skyrescue.data.common import (
    CLASSES,
    GOLDEN_CSV,
    SPLIT_CSV,
    SPLIT_SHARES,
    DataError,
    make_parser,
    read_table,
    run_command,
)

MAX_SHARE_ERROR = 0.03


def find_leaks(split: pd.DataFrame) -> list[str]:
    """A group or file in two splits would let a model be tested on what it has seen."""
    problems = []
    for column in ("group_id", "sha256"):
        splits_per_value = split.groupby(column)["split"].nunique()
        for value in splits_per_value[splits_per_value > 1].index:
            problems.append(f"{column} {value} is in more than one split")
    return problems


def find_share_problems(images: pd.DataFrame, label: str) -> list[str]:
    """Check that these images are divided close to 70/15/15."""
    problems = []
    for name, target in SPLIT_SHARES.items():
        share = (images["split"] == name).mean()
        # The tiny extra stops rounding from failing a share that is exactly on the limit.
        if abs(share - target) > MAX_SHARE_ERROR + 1e-9:
            problems.append(f"{label}: {name} has {share:.1%}, target is {target:.0%}")
    return problems


def find_problems(split: pd.DataFrame, golden: pd.DataFrame) -> list[str]:
    """Run every check and return all problems, so they can be fixed in one go."""
    if split.empty:
        return ["the split file has no rows"]
    problems = find_leaks(split)

    for column, allowed in (("split", list(SPLIT_SHARES)), ("class", CLASSES)):
        for value in sorted(set(split[column]) - set(allowed)):
            problems.append(f"unknown {column}: {value!r}")

    problems += find_share_problems(split, "overall")
    for class_name in CLASSES:
        images = split[split["class"] == class_name]
        missing = [name for name in SPLIT_SHARES if name not in set(images["split"])]
        problems += [f"{class_name} is missing from {name}" for name in missing]
        if not missing:
            problems += find_share_problems(images, class_name)

    synthetic = split[split["is_synthetic"].str.lower() != "false"]
    problems += [f"synthetic image in the split: {path}" for path in synthetic["path"]]

    # Look the split up in the main file; the golden file is edited by hand.
    validation_paths = set(split.loc[split["split"] == "val", "path"])
    for path in golden["path"]:
        if path not in validation_paths:
            problems.append(f"golden candidate is not from validation: {path}")
    return problems


def verify(root: Path) -> None:
    """Stop with an error if any check fails."""
    split = read_table(root / SPLIT_CSV, made_by="split --threshold N")
    golden = read_table(root / GOLDEN_CSV, made_by="split --threshold N")
    problems = find_problems(split, golden)
    if problems:
        raise DataError(f"{len(problems)} problem(s) found:\n  " + "\n  ".join(problems))
    print(f"OK: {len(split)} images and {len(golden)} golden candidates passed every check.")


def main(argv: list[str] | None = None) -> int:
    args = make_parser("Check the saved split for leaks and wrong shares.").parse_args(argv)
    return run_command(lambda: verify(args.root))


if __name__ == "__main__":
    sys.exit(main())
