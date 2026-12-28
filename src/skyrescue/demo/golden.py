"""The golden set: 69 validation photos that a person checks once and the demo is tested on.

It shows what changes when the code or settings change. It does not measure accuracy, because 20 of
the photos were chosen for being wrong.

Run with: python -m skyrescue.demo.golden sheet
          python -m skyrescue.demo.golden mark --bad 3 17 --unsure 8
          python -m skyrescue.demo.golden run
"""

import re
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from skyrescue.data.common import (
    GOLDEN_CSV,
    SPLIT_CSV,
    DataError,
    make_parser,
    read_table,
    run_command,
    write_table,
)
from skyrescue.data.inspect import load_image
from skyrescue.demo.predictor import load_predictor
from skyrescue.train.dataset import select_split
from skyrescue.train.prepare import check_raw_files
from skyrescue.train.report import SUMMARY_MD

CHECKED_CSV = Path("splits/golden_checked.csv")
RESULTS_CSV = Path("reports/golden_results.csv")
SHEET_DIR = Path("data/interim")  # ignored by git: the sheets contain dataset photos
MISTAKES_TITLE = "## Most confident mistakes"
COLUMNS, ROWS = 3, 3
PHOTO_WIDTH, PHOTO_HEIGHT, TEXT_HEIGHT, GAP = 560, 420, 40, 12
CONFIDENCE_CHANGE = 0.01  # smaller changes come from another computer or torch version


# --- 1. Which photos ------------------------------------------------------------------


def read_mistakes(root: Path) -> list[str]:
    """Take the photo paths from the mistakes table of the Sprint 1 report."""
    path = root / SUMMARY_MD
    if not path.is_file():
        raise DataError(f"{path} not found. It is part of the repository.")
    text = path.read_text(encoding="utf-8")
    if MISTAKES_TITLE not in text:
        raise DataError(f"{path} has no section '{MISTAKES_TITLE}'.")
    section = text.split(MISTAKES_TITLE)[1].split("\n## ")[0]
    return re.findall(r"^\| (data/raw/.+?) \|", section, flags=re.MULTILINE)


def list_golden(root: Path) -> pd.DataFrame:
    """Return all golden photos with a fixed number, each photo once.

    The label comes from the split file. A photo outside validation stops the
    command, because looking at test photos is not allowed.
    """
    candidates = read_table(root / GOLDEN_CSV, made_by="split --threshold N")["path"].tolist()
    paths = list(dict.fromkeys(candidates + read_mistakes(root)))
    val = select_split(read_table(root / SPLIT_CSV, made_by="split --threshold N"), "val")
    val = val.set_index("path")
    outside = [path for path in paths if path not in val.index]
    if outside:
        raise DataError(f"Golden photos that are not in validation: {', '.join(outside)}")
    golden = val.loc[paths, ["class", "sha256"]].reset_index()
    golden.insert(0, "number", range(1, len(golden) + 1))
    return golden


# --- 2. sheet -------------------------------------------------------------------------


def draw_sheet(rows: pd.DataFrame, root: Path) -> Image.Image:
    """Draw up to nine photos with number and label. The whole photo is shown, never cropped."""
    width = COLUMNS * (PHOTO_WIDTH + GAP) + GAP
    height = ROWS * (PHOTO_HEIGHT + TEXT_HEIGHT + GAP) + GAP
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=26)
    for place, row in enumerate(rows.to_dict("records")):
        left = GAP + (place % COLUMNS) * (PHOTO_WIDTH + GAP)
        top = GAP + (place // COLUMNS) * (PHOTO_HEIGHT + TEXT_HEIGHT + GAP)
        draw.text((left, top), f"{row['number']}: {row['class']}", fill="black", font=font)
        photo = ImageOps.contain(load_image(root / row["path"]), (PHOTO_WIDTH, PHOTO_HEIGHT))
        sheet.paste(photo, (left, top + TEXT_HEIGHT))
    return sheet


def make_sheets(root: Path) -> None:
    """Save the numbered pictures that are used to judge the labels."""
    golden = list_golden(root)
    check_raw_files(golden, root)
    folder = root / SHEET_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("golden_sheet_*.png"):
        old.unlink()
    per_sheet = COLUMNS * ROWS
    for page, start in enumerate(range(0, len(golden), per_sheet), start=1):
        path = folder / f"golden_sheet_{page}.png"
        draw_sheet(golden.iloc[start : start + per_sheet], root).save(path)
        print(f"Saved {path}")
    print(f"Done: {len(golden)} photos. Never share or commit these pictures.")
    print("Next: python -m skyrescue.demo.golden mark --bad NUMBERS --unsure NUMBERS")


# --- 3. mark --------------------------------------------------------------------------


def mark(root: Path, bad: list[int], unsure: list[int]) -> None:
    """Save the judgement of the person. The labels in the split file never change."""
    golden = list_golden(root)
    unknown = sorted((set(bad) | set(unsure)) - set(golden["number"]))
    if unknown:
        raise DataError(f"Unknown numbers: {unknown}. Use 1 to {len(golden)}.")
    both = sorted(set(bad) & set(unsure))
    if both:
        raise DataError(f"These numbers are in --bad and in --unsure: {both}")
    golden["judgement"] = [
        "bad" if number in bad else "unsure" if number in unsure else "ok"
        for number in golden["number"]
    ]
    write_table(golden.drop(columns="sha256"), root / CHECKED_CSV)
    counts = golden["judgement"].value_counts()
    print(", ".join(f"{name}: {counts.get(name, 0)}" for name in ("ok", "bad", "unsure")))
    print(f"Saved {root / CHECKED_CSV}. Running mark again replaces it completely.")


# --- 4. run ---------------------------------------------------------------------------


def predict_golden(root: Path) -> pd.DataFrame:
    """Judge every golden photo with the predictor of the demo."""
    predictor = load_predictor(root)
    golden = list_golden(root)
    check_raw_files(golden, root)
    results = [predictor.predict(load_image(root / path)) for path in golden["path"]]
    return pd.DataFrame(
        {
            "number": golden["number"],
            "path": golden["path"],
            "label": golden["class"],
            "status": [item.status for item in results],
            "predicted_class": [item.class_name for item in results],
            "confidence": [f"{item.confidence:.4f}" for item in results],
        }
    )


def find_changes(old: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    """Describe every photo whose answer is different from the saved one."""
    old, new = old.set_index("path"), new.set_index("path")
    changes = [f"no longer in the golden set: {path}" for path in old.index.difference(new.index)]
    for path, after in new.iterrows():
        if path not in old.index:
            changes.append(f"new in the golden set: {path}")
            continue
        before = old.loc[path]
        same_answer = all(before[key] == after[key] for key in ("status", "predicted_class"))
        difference = abs(float(before["confidence"]) - float(after["confidence"]))
        if not same_answer or difference >= CONFIDENCE_CHANGE:
            changes.append(
                f"{after['number']}: {before['status']} {before['predicted_class']} "
                f"{before['confidence']} -> {after['status']} {after['predicted_class']} "
                f"{after['confidence']} ({path})"
            )
    return changes


def run_golden(root: Path, save: bool = False) -> None:
    """Save the first result. Later, only compare with it, unless --save is given.

    If every run replaced the saved result, a change would be shown once and then be forgotten.
    """
    new = predict_golden(root)
    path = root / RESULTS_CSV
    print("Statuses: " + ", ".join(f"{k}: {v}" for k, v in new["status"].value_counts().items()))
    if path.is_file():
        changes = find_changes(read_table(path, made_by="golden"), new)
        print(f"{len(changes)} change(s) since the saved result.")
        for change in changes:
            print(f"  {change}")
        if not save:
            if changes:
                print("The saved result was kept. Use --save to replace it.")
            return
    write_table(new, path)
    print(f"Saved {path}")


def main(argv: list[str] | None = None) -> int:
    parser = make_parser("Check the golden photos.")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("sheet", help="draw numbered pictures of all golden photos")
    marker = actions.add_parser("mark", help="save which labels are wrong; all others are ok")
    marker.add_argument("--bad", nargs="*", type=int, default=[], help="the label is wrong")
    marker.add_argument("--unsure", nargs="*", type=int, default=[], help="hard to say")
    runner = actions.add_parser("run", help="judge the photos and compare with the saved result")
    runner.add_argument("--save", action="store_true", help="replace the saved result")
    args = parser.parse_args(argv)
    if args.action == "sheet":
        return run_command(lambda: make_sheets(args.root))
    if args.action == "mark":
        return run_command(lambda: mark(args.root, args.bad, args.unsure))
    return run_command(lambda: run_golden(args.root, args.save))


if __name__ == "__main__":
    sys.exit(main())
