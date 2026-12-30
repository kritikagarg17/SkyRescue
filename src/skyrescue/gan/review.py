"""Let a person judge 100 random fakes, and apply the rule that was fixed before the training.

The limit is the same for both attempts. The question became clearer for attempt 2, see RULES.

Run with: python -m skyrescue.gan.review --out FOLDER
          python -m skyrescue.gan.review --out FOLDER --reject 3 17 (or --reject alone for none)
"""

import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from skyrescue.data.common import SEED, DataError, file_hash, run_command, write_table
from skyrescue.data.inspect import load_image
from skyrescue.gan.common import (
    CONFIG_FILE,
    FAKE_DIR,
    REVIEW_FILE,
    REVIEW_PHOTOS_FILE,
    SHEET_DIR,
    attempt_folder,
    gan_parser,
    read_finished_config,
    read_text_table,
    replace_safely,
)
from skyrescue.gan.generate import read_synthetic
from skyrescue.train.prepare import processed_path
from skyrescue.train.run import read_json, write_json

REVIEWED = 100
MOST_REJECTED = 0.5  # fixed before the training. More than this and the attempt fails.
RULES = {
    1: "Reject a fake for: no believable flood water, melted or impossible buildings, or\n"
    "strong artefacts.",
    2: "Is there land in the fake that now looks covered by water?\n"
    "No, unsure or broken means reject. Water that was already in the original does not count.",
}
COLUMNS, ROWS = 2, 4
PHOTO, GAP, TEXT = (460, 345), 12, 36
JPEG_QUALITY = 92


def passes(rejected: int, reviewed: int) -> bool:
    """Apply the fixed rule: at most half may be rejected."""
    return rejected <= MOST_REJECTED * reviewed


def choose_for_review(table: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Draw 100 random fakes, so nobody can show only the good ones."""
    order = np.random.default_rng(seed).permutation(len(table))[:REVIEWED]
    photos = table.iloc[order][["path", "sha256", "parent_image"]].reset_index(drop=True)
    photos.insert(0, "number", range(1, len(photos) + 1))
    return photos


def draw_sheet(photos: pd.DataFrame, folder: Path, root: Path) -> Image.Image:
    """Draw each original with its fake on the right. Nothing is cropped."""
    pair = 2 * PHOTO[0] + GAP
    size = (COLUMNS * (pair + 3 * GAP) + GAP, ROWS * (PHOTO[1] + TEXT + GAP) + GAP)
    sheet = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=26)
    for place, row in enumerate(photos.to_dict("records")):
        left = GAP + (place % COLUMNS) * (pair + 3 * GAP)
        top = GAP + (place // COLUMNS) * (PHOTO[1] + TEXT + GAP)
        draw.text((left, top), f"{row['number']}: original, then fake", fill="black", font=font)
        files = [
            root / processed_path(row["parent_image"]),
            folder / FAKE_DIR / Path(row["path"]).name,
        ]
        for number, file in enumerate(files):
            picture = ImageOps.contain(load_image(file), PHOTO)
            sheet.paste(picture, (left + number * (PHOTO[0] + GAP), top + TEXT))
    return sheet


def make_sheets(root: Path, out: Path, attempt: int) -> None:
    """Save the numbered contact sheets."""
    folder = attempt_folder(out, attempt)
    read_finished_config(folder)
    photos = choose_for_review(read_synthetic(root, folder))
    for row in photos.to_dict("records"):
        file = folder / FAKE_DIR / Path(row["path"]).name
        if not file.is_file() or file_hash(file, "sha256") != row["sha256"]:
            raise DataError(f"{file} is missing or was changed.")
    per_sheet = COLUMNS * ROWS
    for page, start in enumerate(range(0, len(photos), per_sheet), start=1):
        sheet = draw_sheet(photos.iloc[start : start + per_sheet], folder, root)
        replace_safely(
            folder / SHEET_DIR / f"sheet_{page:02d}.jpg",
            lambda part, sheet=sheet: sheet.save(part, format="JPEG", quality=JPEG_QUALITY),
        )
    replace_safely(folder / REVIEW_PHOTOS_FILE, lambda part: write_table(photos, part))
    print(f"Saved {page} sheets with {len(photos)} fakes in {folder / SHEET_DIR}.")
    print(RULES[attempt])
    print("Then run the review again with --reject NUMBERS.")


def save_review(out: Path, attempt: int, rejected: list[int], replace: bool = False) -> None:
    """Save the judgement. Changing it later is possible for typing mistakes, but is recorded."""
    folder = attempt_folder(out, attempt)
    read_finished_config(folder)
    photos = read_text_table(folder / REVIEW_PHOTOS_FILE, made_by="review")
    numbers = set(photos["number"].astype(int))
    rejected = sorted(set(rejected))
    unknown = [number for number in rejected if number not in numbers]
    if unknown:
        raise DataError(f"Unknown numbers: {unknown}. Use 1 to {len(photos)}.")

    path = folder / REVIEW_FILE
    replaced = 0
    if path.is_file():
        old = read_json(path)
        if old["rejected"] == rejected:
            print("This review is already saved.")
            return
        if attempt == 1 and (attempt_folder(out, 2) / CONFIG_FILE).is_file():
            raise DataError("Attempt 2 has started, so the review of attempt 1 is final.")
        if not replace:
            raise DataError(
                "A review is already saved. Use --replace only to correct a typing mistake. The "
                "report then says that the review was changed."
            )
        replaced = old["times_replaced"] + 1
    review = {
        "reviewed": len(photos),
        "rejected": rejected,
        "reject_rate": len(rejected) / len(photos),
        "passed": passes(len(rejected), len(photos)),
        "times_replaced": replaced,
        "reviewed_at": datetime.now(UTC).isoformat(),
    }
    replace_safely(path, lambda part: write_json(review, part))
    print(f"Rejected: {len(rejected)} of {len(photos)} ({review['reject_rate']:.1%}).")
    if review["passed"]:
        print(f"Attempt {attempt} PASSES: at most {MOST_REJECTED:.0%} were rejected.")
    elif attempt == 1:
        print("Attempt 1 FAILS. One last attempt is allowed: train with --attempt 2.")
    else:
        print("Attempt 2 FAILS too. There is no third attempt, and the report says so.")


def main(argv: list[str] | None = None) -> int:
    parser = gan_parser("Make the review sheets, or save the judgement with --reject.")
    parser.add_argument(
        "--reject", type=int, nargs="*", help="numbers of bad fakes; without numbers: none is bad"
    )
    parser.add_argument("--replace", action="store_true", help="correct a saved review")
    args = parser.parse_args(argv)
    if args.reject is None:
        return run_command(lambda: make_sheets(args.root, args.out, args.attempt))
    return run_command(lambda: save_review(args.out, args.attempt, args.reject, args.replace))


if __name__ == "__main__":
    sys.exit(main())
