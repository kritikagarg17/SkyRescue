"""Stop before a long training if Google Drive could become full.

Run with: python -m skyrescue.gan.space --out FOLDER [--attempt 2]
"""

import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from skyrescue.data.common import DataError, run_command
from skyrescue.gan.common import (
    CHECKPOINT_FILE,
    DONE_FILE,
    WATCH_FILE,
    attempt_folder,
    gan_parser,
)

GIGABYTE = 1024**3
NEEDED = 8 * GIGABYTE  # for a whole attempt, with some room to spare
SMALLEST_NEED = 1 * GIGABYTE  # the new checkpoint is written before the old one goes away
DRIVE = Path("/content/drive")


def already_written(folder: Path) -> int:
    """Count what this attempt has already written, also what is no longer visible.

    Every save replaces the checkpoint, and Drive may move the old one to the trash, where it still
    takes up space. That space was part of the 8 GB, so it must not be asked for a second time.
    """
    if not folder.is_dir():
        return 0
    visible = sum(file.stat().st_size for file in folder.rglob("*") if file.is_file())
    checkpoint, watch = folder / CHECKPOINT_FILE, folder / WATCH_FILE
    if not (checkpoint.is_file() and watch.is_file()):
        return visible
    saves = len(pd.read_csv(watch))  # one row per save
    return visible + max(0, saves - 1) * checkpoint.stat().st_size


def space_needed(folder: Path) -> int:
    """Return what the rest of this attempt can still need. A finished training needs nothing."""
    if (folder / DONE_FILE).is_file():
        return 0
    return max(NEEDED - already_written(folder), SMALLEST_NEED)


def nearest_folder(path: Path) -> Path:
    """Before the first run our folder does not exist, so ask about the folder above it."""
    path = path.absolute()
    while not path.exists():
        path = path.parent
    return path


def check_space(out: Path, attempt: int, disk_usage: Callable = shutil.disk_usage) -> None:
    """Stop with a clear message if there is too little free space."""
    folder = attempt_folder(out, attempt)
    place = nearest_folder(folder)
    usage = disk_usage(place)
    needed, written = space_needed(folder), already_written(folder)
    print(
        f"Free: {usage.free / GIGABYTE:.1f} of {usage.total / GIGABYTE:.1f} GB. "
        f"Already written by this attempt: {written / GIGABYTE:.1f} GB. "
        f"Still needed: {needed / GIGABYTE:.1f} GB."
    )
    if out.is_relative_to(DRIVE) and usage.total == disk_usage(Path("/content")).total:
        print(
            "WARNING: this looks like the size of Colab's own disk and not of your Drive. Check "
            "the free space yourself at https://drive.google.com/settings/storage"
        )
    if usage.free < needed:
        raise DataError(
            f"Not enough free space: {usage.free / GIGABYTE:.1f} GB free, "
            f"{needed / GIGABYTE:.1f} GB needed. Delete files you do not need AND empty the Google "
            "Drive trash (Drive > Trash > Empty trash), because deleted files still take up space "
            "there. Look first for anything you want to keep. It can take a few minutes until "
            "Colab sees the new free space."
        )
    print("There is enough space.")


def main(argv: list[str] | None = None) -> int:
    args = gan_parser("Check the free space before training.").parse_args(argv)
    return run_command(lambda: check_space(args.out, args.attempt))


if __name__ == "__main__":
    sys.exit(main())
