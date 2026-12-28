"""Check the raw images against the split, then save small copies for training.

Run with: python -m skyrescue.train.prepare
"""

import os
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

from skyrescue.data.common import (
    SPLIT_CSV,
    DataError,
    file_hash,
    make_parser,
    read_table,
    run_command,
)
from skyrescue.data.inspect import load_image

RAW_PREFIX = "data/raw/"
PROCESSED_PREFIX = "data/processed/"
SHORTER_SIDE = 256
JPEG_QUALITY = 95
PROBLEMS_SHOWN = 20


def processed_path(raw_path: str) -> str:
    """Say where the small copy of a raw image lives. It is always a .jpg."""
    if not raw_path.startswith(RAW_PREFIX):
        raise DataError(f"Expected a path that starts with {RAW_PREFIX}, got {raw_path}")
    return str(Path(raw_path).with_suffix(".jpg").as_posix()).replace(
        RAW_PREFIX, PROCESSED_PREFIX, 1
    )


def check_raw_files(split: pd.DataFrame, root: Path) -> None:
    """Stop unless every image is exactly the file the split was made from.

    Training on other files would make the results impossible to repeat.
    """
    problems = []
    for path, expected in zip(split["path"], split["sha256"], strict=True):
        if not (root / path).is_file():
            problems.append(f"missing: {path}")
        elif file_hash(root / path, "sha256") != expected:
            problems.append(f"sha256 is different: {path}")
    if problems:
        shown = problems[:PROBLEMS_SHOWN]
        if len(problems) > len(shown):
            shown.append(f"... and {len(problems) - len(shown)} more")
        raise DataError(
            f"{len(problems)} of {len(split)} files do not match {SPLIT_CSV.as_posix()}:\n  "
            + "\n  ".join(shown)
            + "\nRun 'python -m skyrescue.data.download' first. If it still fails, do not train."
        )


def shrink(image: Image.Image) -> Image.Image:
    """Resize so the shorter side is 256 pixels, keeping the proportions."""
    scale = SHORTER_SIDE / min(image.size)
    size = (round(image.width * scale), round(image.height * scale))
    return image.resize(size, Image.Resampling.BICUBIC)


def save_small_copy(source: Path, target: Path) -> None:
    """Save through a temporary name, so an interrupted run never leaves half an image."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    shrink(load_image(source)).save(temporary, format="JPEG", quality=JPEG_QUALITY)
    os.replace(temporary, target)


def prepare(root: Path) -> None:
    """Prepare all splits. Test is only resized here, never trained on or evaluated."""
    split = read_table(root / SPLIT_CSV, made_by="split --threshold N")
    targets = [processed_path(path) for path in split["path"]]
    if len(set(targets)) != len(targets):
        raise DataError("Two raw images would get the same name in data/processed.")

    print(f"Checking {len(split)} raw files...")
    check_raw_files(split, root)

    made = 0
    print("Saving small copies...")
    for number, (path, target) in enumerate(zip(split["path"], targets, strict=True), start=1):
        if not (root / target).exists():
            save_small_copy(root / path, root / target)
            made += 1
        if number % 1000 == 0:
            print(f"  {number} of {len(split)}")
    print(f"Done: {made} copies saved, {len(split) - made} were already there.")


def main(argv: list[str] | None = None) -> int:
    args = make_parser("Check the raw images and save small copies.").parse_args(argv)
    return run_command(lambda: prepare(args.root))


if __name__ == "__main__":
    sys.exit(main())
