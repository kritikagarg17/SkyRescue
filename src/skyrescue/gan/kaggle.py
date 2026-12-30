"""Bring the files of attempt 2 into a Kaggle session and out of it again.

Kaggle shows added files below /kaggle/input, but the folders in between differ. So we search for
the files by name and print where they were.

Run with: python -m skyrescue.gan.kaggle start --input /kaggle/input --out FOLDER
          python -m skyrescue.gan.kaggle pack --out FOLDER
"""

import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from skyrescue.data.common import DataError, make_parser, run_command
from skyrescue.gan.common import (
    CHECKPOINT_FILE,
    CHOICE_FILE,
    CONFIG_FILE,
    DONE_FILE,
    REVIEW_FILE,
    SYNTHETIC_FILE,
    WATCH_FILE,
    attempt_folder,
    replace_safely,
)
from skyrescue.train.run import read_json

ZIP_NAME = "attempt2.zip"


def attempt_of(folder: Path) -> int | None:
    """Read from the settings to which attempt a folder belongs."""
    config = folder / CONFIG_FILE
    return read_json(config).get("attempt") if config.is_file() else None


def find_first_review(source: Path) -> Path:
    """Find the review of attempt 1. A saved attempt 2 can hold a review too, which is not it."""
    found = [file for file in sorted(source.rglob(REVIEW_FILE)) if attempt_of(file.parent) != 2]
    if not found:
        raise DataError(
            f"No {REVIEW_FILE} of attempt 1 below {source}. Add it to the notebook as a private "
            "dataset (Add Input)."
        )
    if len({file.read_bytes() for file in found}) > 1:
        raise DataError(f"Different reviews found: {', '.join(map(str, found))}. Keep only one.")
    if "passed" not in read_json(found[0]):
        raise DataError(f"{found[0]} is not a review of the GAN.")
    return found[0]


def progress_of(folder: Path) -> tuple:
    """Say how far a copy of attempt 2 is, so that the furthest one can be continued."""
    steps = len(pd.read_csv(folder / WATCH_FILE)) if (folder / WATCH_FILE).is_file() else 0
    later = (DONE_FILE, CHOICE_FILE, SYNTHETIC_FILE, REVIEW_FILE)
    return steps, *((folder / name).is_file() for name in later)


def copy_attempt(source: Path, target: Path) -> None:
    """Copy under another name first, so that a stop never leaves half an attempt."""
    temporary = target.with_name(target.name + ".part")
    shutil.rmtree(temporary, ignore_errors=True)  # only what an earlier copy left behind
    for file in source.rglob("*"):
        if file.is_file():
            copy = temporary / file.relative_to(source)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, copy)  # not the permissions, because Kaggle's input is read-only
    temporary.rename(target)


def restore_attempt(source: Path, out: Path) -> None:
    """Continue from an earlier session, if one was added and nothing is here yet."""
    target = attempt_folder(out, 2)
    if (target / CONFIG_FILE).is_file():
        print(f"Continuing with {target}, which is already here.")
        return
    with tempfile.TemporaryDirectory() as unpacked:
        # Kaggle may or may not have unpacked our zip.
        for number, file in enumerate(sorted(source.rglob(ZIP_NAME))):
            with zipfile.ZipFile(file) as archive:
                archive.extractall(Path(unpacked, str(number)))
        folders = [
            file.parent
            for place in (source, Path(unpacked))
            for file in sorted(place.rglob(CONFIG_FILE))
            if attempt_of(file.parent) == 2 and (file.parent / CHECKPOINT_FILE).is_file()
        ]
        if not folders:
            print("No earlier session of attempt 2 found, so it starts from the beginning.")
            return
        best = max(folders, key=progress_of)
        copy_attempt(best, target)
        print(f"Continuing an earlier session with {progress_of(target)[0]} saves.")


def start(source: Path, out: Path) -> None:
    """Prepare the working folder from the added files."""
    review = find_first_review(source)
    values = read_json(review)
    print(f"Review of attempt 1: {review}")
    print(f"It rejected {len(values['rejected'])} of {values['reviewed']}.")
    target = attempt_folder(out, 1) / REVIEW_FILE
    replace_safely(target, lambda part: shutil.copyfile(review, part))
    restore_attempt(source, out)


def pack(out: Path) -> Path:
    """Put attempt 2 into one zip next to the GAN folder. It holds photos: keep it private."""
    folder = attempt_folder(out, 2)
    if not (folder / CONFIG_FILE).is_file():
        raise DataError(f"There is nothing to pack in {folder}.")
    files = [file for file in sorted(folder.rglob("*")) if file.is_file()]
    files = [file for file in files if file.suffix != ".part"]

    def write(part: Path) -> None:
        # Weights and JPEGs hardly get smaller, so they are only stored.
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as archive:
            for file in files:
                archive.write(file, file.relative_to(out).as_posix())

    path = out.parent / ZIP_NAME
    replace_safely(path, write)
    print(f"Packed {len(files)} files, {path.stat().st_size / 1024**2:.0f} MB: {path}")
    if not (folder / DONE_FILE).is_file():
        print("The training is NOT finished. Add this output as input and run the notebook again.")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = make_parser("Move the files of attempt 2 into and out of a Kaggle session.")
    parser.add_argument("action", choices=["start", "pack"])
    parser.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "start":
        return run_command(lambda: start(args.input, args.out))
    return run_command(lambda: pack(args.out))


if __name__ == "__main__":
    sys.exit(main())
