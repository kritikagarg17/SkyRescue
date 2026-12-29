"""Make the synthetic flood photos with the chosen snapshot, and the table that describes them.

Run with: python -m skyrescue.gan.generate --out FOLDER --snapshot N
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from skyrescue.data.common import SEED, DataError, file_hash, run_command, write_table
from skyrescue.gan.choose import load_chosen_generator
from skyrescue.gan.common import (
    FAKE_DIR,
    SYNTHETIC_FILE,
    attempt_folder,
    gan_parser,
    read_finished_config,
    read_text_table,
    replace_safely,
)
from skyrescue.gan.data import (
    AllowedPhotos,
    check_same_floodable,
    fakes_needed,
    read_gan_photos,
    to_image,
    to_tensor,
)
from skyrescue.gan.networks import repaint
from skyrescue.train.prepare import JPEG_QUALITY, PROCESSED_PREFIX

COLUMNS = [
    "path",
    "class",
    "source",
    "split",
    "sha256",
    "group_id",
    "is_synthetic",
    "parent_image",
]


def fake_path(attempt: int, number: int) -> str:
    return f"{PROCESSED_PREFIX}gan/attempt{attempt}/fake_{number:03d}.jpg"


def choose_parents(normals: pd.DataFrame, count: int, seed: int = SEED) -> pd.DataFrame:
    """Draw the normal photos to repaint. There is only one per group, so all scenes differ."""
    if len(normals) < count:
        raise DataError(f"{count} parents are needed, but there are only {len(normals)}.")
    order = np.random.default_rng(seed).permutation(len(normals))
    return normals.iloc[order[:count]].reset_index(drop=True)


def check_synthetic(table: pd.DataFrame, split: pd.DataFrame) -> None:
    """Stop unless every row is a fake flood in train, made from its own real train photo."""
    problems = []
    if table.columns.tolist() != COLUMNS:
        raise DataError(f"{SYNTHETIC_FILE} must have the columns {', '.join(COLUMNS)}.")
    if len(table) != fakes_needed(split):
        problems.append(f"it has {len(table)} rows instead of {fakes_needed(split)}")
    if (table["split"] != "train").any():
        problems.append("a synthetic photo is outside train")
    if (table["class"] != "flood").any():
        problems.append("a synthetic photo is not called flood")
    if (table["is_synthetic"] != "true").any():
        problems.append("a row is not marked as synthetic")
    if table["path"].duplicated().any():
        problems.append("a path is there twice")
    if table["parent_image"].duplicated().any() or table["group_id"].duplicated().any():
        problems.append("two fakes have the same parent or group")
    real = split[
        (split["split"] == "train")
        & (split["class"] == "normal")
        & (split["is_synthetic"].str.lower() == "false")
    ]
    known = set(zip(real["path"], real["group_id"], strict=True))
    if not set(zip(table["parent_image"], table["group_id"], strict=True)) <= known:
        problems.append("a parent is not a real normal photo from train")
    if problems:
        raise DataError(f"{SYNTHETIC_FILE} is wrong: {'; '.join(problems)}.")


def save_like_prepare(image: Image.Image, path: Path) -> None:
    """Use the format and quality of the real copies, so JPEG traces are no clue for "fake"."""
    replace_safely(path, lambda part: image.save(part, format="JPEG", quality=JPEG_QUALITY))


def copy_to_project(table: pd.DataFrame, folder: Path, root: Path) -> None:
    """Put the fakes next to the real copies on this computer, and check every file."""
    for path, expected in zip(table["path"], table["sha256"], strict=True):
        source = folder / FAKE_DIR / Path(path).name
        if not source.is_file() or file_hash(source, "sha256") != expected:
            raise DataError(f"{source} is missing or was changed.")
        replace_safely(root / path, lambda part, source=source: shutil.copyfile(source, part))


def read_synthetic(root: Path, folder: Path) -> pd.DataFrame:
    """Read the table of one attempt and check it against the split."""
    config = read_finished_config(folder)
    check_same_floodable(root, config)
    split, normals, _ = read_gan_photos(root, config["attempt"])
    table = read_text_table(folder / SYNTHETIC_FILE, made_by="generate")
    check_synthetic(table, split)
    if not table["parent_image"].isin(normals["path"]).all():
        raise DataError(f"{SYNTHETIC_FILE} is wrong: the GAN may not use one of the parents.")
    return table


def generate(root: Path, out: Path, attempt: int, snapshot: int) -> None:
    """Make all fakes once. Later runs only copy them back, for example to a new Colab machine."""
    folder = attempt_folder(out, attempt)
    generator, choice = load_chosen_generator(folder)
    if snapshot != choice["snapshot"]:
        raise DataError(f"You recorded snapshot {choice['snapshot']}, not {snapshot}.")
    if (folder / SYNTHETIC_FILE).is_file():
        table = read_synthetic(root, folder)
        copy_to_project(table, folder, root)
        print(f"The {len(table)} fakes already existed. They were checked and copied.")
        return

    check_same_floodable(root, read_finished_config(folder))
    split, normals, floods = read_gan_photos(root, attempt)
    photos = AllowedPhotos(root, normals, floods)
    parents = choose_parents(normals, fakes_needed(split))
    rows = []
    for number, parent in enumerate(parents.to_dict("records"), start=1):
        path = fake_path(attempt, number)
        target = folder / FAKE_DIR / Path(path).name
        fake = repaint(generator, to_tensor(photos.open(parent["path"])))
        save_like_prepare(to_image(fake), target)
        rows.append(
            [
                path,
                "flood",
                f"cyclegan_attempt{attempt}",
                "train",
                file_hash(target, "sha256"),
                parent["group_id"],
                "true",
                parent["path"],
            ]
        )
    table = pd.DataFrame(rows, columns=COLUMNS)
    check_synthetic(table, split)
    copy_to_project(table, folder, root)
    # Last of all, so a table always means that all fakes are there.
    replace_safely(folder / SYNTHETIC_FILE, lambda part: write_table(table, part))
    print(f"Done: {len(table)} fakes in {folder / FAKE_DIR}. Never share or commit them.")
    print("Next: python -m skyrescue.gan.review")


def main(argv: list[str] | None = None) -> int:
    parser = gan_parser("Make the synthetic flood photos.")
    parser.add_argument("--snapshot", type=int, required=True, help="the snapshot you recorded")
    args = parser.parse_args(argv)
    return run_command(lambda: generate(args.root, args.out, args.attempt, args.snapshot))


if __name__ == "__main__":
    sys.exit(main())
