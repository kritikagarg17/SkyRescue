"""Repaint your own or openly licensed photos, to have examples that may be shown in public.

Run with: python -m skyrescue.gan.apply --out FOLDER --input PHOTOS --output RESULTS
"""

import sys
from pathlib import Path

from skyrescue.data.common import SPLIT_CSV, DataError, file_hash, read_table, run_command
from skyrescue.data.inspect import BROKEN_IMAGE_ERRORS, IMAGE_EXTENSIONS, load_image
from skyrescue.gan.choose import load_chosen_generator
from skyrescue.gan.common import attempt_folder, gan_parser
from skyrescue.gan.data import to_image, to_tensor
from skyrescue.gan.generate import save_like_prepare
from skyrescue.gan.networks import repaint
from skyrescue.train.prepare import shrink

DATASET_FOLDERS = ("data/raw", "data/processed", "data/interim")


def refuse_dataset_photos(files: list[Path], root: Path) -> None:
    """Stop if a photo comes from the dataset, because these results are meant to be shown."""
    hashes = set(read_table(root / SPLIT_CSV, made_by="split --threshold N")["sha256"])
    folders = [(root / name).resolve() for name in DATASET_FOLDERS]
    for file in files:
        inside = any(file.resolve().is_relative_to(folder) for folder in folders)
        if inside or file_hash(file, "sha256") in hashes:
            raise DataError(
                f"{file} is a dataset photo. Use only photos you took or that have an open licence."
            )


def apply(root: Path, out: Path, attempt: int, photos: Path, results: Path) -> None:
    """Repaint every photo of a folder, at the same scale as in the training."""
    if not photos.is_dir():
        raise DataError(f"{photos} is not a folder.")
    files = sorted(file for file in photos.iterdir() if file.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise DataError(f"No photos found in {photos}.")
    if photos.resolve() == results.resolve():
        raise DataError("Choose another --output folder, so that no photo is replaced.")
    refuse_dataset_photos(files, root)
    generator, choice = load_chosen_generator(attempt_folder(out, attempt))
    for file in files:
        try:
            photo = shrink(load_image(file))
        except BROKEN_IMAGE_ERRORS as error:
            raise DataError(f"{file} cannot be read: {error}") from error
        # The old ending stays in the name, so "a.jpg" and "a.png" get different results.
        fake = to_image(repaint(generator, to_tensor(photo)))
        save_like_prepare(fake, results / f"{file.name}_flood.jpg")
    print(f"Done: {len(files)} photos repainted with snapshot {choice['snapshot']} in {results}")
    print("Before you publish one, check its licence and say that it is a synthetic picture.")


def main(argv: list[str] | None = None) -> int:
    parser = gan_parser("Repaint your own or openly licensed photos.")
    parser.add_argument("--input", type=Path, required=True, help="folder with your photos")
    parser.add_argument("--output", type=Path, default=Path("data/gan_examples"))
    args = parser.parse_args(argv)
    return run_command(lambda: apply(args.root, args.out, args.attempt, args.input, args.output))


if __name__ == "__main__":
    sys.exit(main())
