"""Test the finished rule on damaged validation photos. Nothing is tuned on the result.

Run with: python -m skyrescue.demo.robustness
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from skyrescue.data.common import (
    SEED,
    SPLIT_CSV,
    make_parser,
    markdown_table,
    read_table,
    run_command,
    write_text,
)
from skyrescue.data.inspect import load_image
from skyrescue.demo.calibrate import percent
from skyrescue.demo.predictor import Predictor, load_predictor, make_small
from skyrescue.demo.rules import measure_rule, share
from skyrescue.train.dataset import select_split
from skyrescue.train.metrics import compute_metrics
from skyrescue.train.prepare import check_raw_files
from skyrescue.train.report import class_numbers

REPORT = Path("reports/demo_robustness.md")
# One medium strength each, fixed before any result was seen.
BLUR_SIGMA = 2.0
DARK_FACTOR = 0.4
HAZE_SHARE, HAZE_GREY = 0.45, 230
NOISE_SIGMA = 20
DESCRIPTIONS = {
    "clean": "the photo as it is",
    "blur": f"Gaussian blur, sigma {BLUR_SIGMA} pixels",
    "dark": f"brightness times {DARK_FACTOR}",
    "haze": f"mixed with {HAZE_SHARE:.0%} light grey",
    "noise": f"random noise, standard deviation {NOISE_SIGMA} of 255",
}


def damage(small: Image.Image, condition: str, seed: int) -> Image.Image:
    """Damage the small photo, so the strength is the same for large and small originals."""
    pixels = np.asarray(small)
    if condition == "clean":
        return small
    if condition == "blur":
        pixels = cv2.GaussianBlur(pixels, (0, 0), BLUR_SIGMA)
    elif condition == "dark":
        pixels = cv2.convertScaleAbs(pixels, alpha=DARK_FACTOR)
    elif condition == "haze":
        grey = np.full_like(pixels, HAZE_GREY)
        pixels = cv2.addWeighted(pixels, 1 - HAZE_SHARE, grey, HAZE_SHARE, 0)
    elif condition == "noise":
        noise = np.random.default_rng(seed).normal(0, NOISE_SIGMA, pixels.shape)
        pixels = np.clip(np.rint(pixels + noise), 0, 255).astype(np.uint8)
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return Image.fromarray(pixels)


def measure_conditions(predictor: Predictor, val: pd.DataFrame, root: Path) -> dict[str, dict]:
    """Judge every photo in every condition with exactly the rule of the demo."""
    true = class_numbers(val["class"])
    predicted = {condition: [] for condition in DESCRIPTIONS}
    status = {condition: [] for condition in DESCRIPTIONS}
    noisy = {condition: [] for condition in DESCRIPTIONS}
    for number, path in enumerate(val["path"], start=1):
        small = make_small(load_image(root / path))
        for condition in DESCRIPTIONS:
            # Its own seed per photo: different noise on every photo, the same in every run.
            result = predictor.predict_small(damage(small, condition, SEED + number))
            predicted[condition].append(result.ranking[0])
            status[condition].append(result.status)
            noisy[condition].append(result.noisy)
        if number % 200 == 0:
            print(f"  {number} of {len(val)}")
    results = {}
    for condition in DESCRIPTIONS:
        classes = np.array(predicted[condition])
        results[condition] = {
            "macro_f1": compute_metrics(true, classes)["macro_f1"],
            "noisy": share(np.array(noisy[condition])),
            **measure_rule(true, classes, np.array(status[condition], dtype=object)),
        }
    return results


def build_report(results: dict[str, dict], warning: str) -> str:
    """List every condition, good or bad."""
    rows = [
        [
            condition,
            DESCRIPTIONS[condition],
            f"{item['macro_f1']:.3f}",
            f"{percent(item['missed'])} ({item['missed_count']} of {item['disasters']})",
            percent(item["not_sure"]),
            percent(item["false_alarm"]),
            percent(item["noisy"]),
        ]
        for condition, item in results.items()
    ]
    sections = [
        "# Demo robustness",
        "Written by `python -m skyrescue.demo.robustness`. Do not edit by hand.",
        "The final rule on the validation photos, clean and damaged with OpenCV and numpy. The "
        "damage is added after the photo was made small.",
        markdown_table(
            ["condition", "what was done", "macro-F1", "missed disasters", "NOT SURE",
             "false alarms", "above noise limit"],
            rows,
        ),
        "- Macro-F1 looks only at the top class. The other columns use the full rule.\n"
        "- Compare the rows with the clean row. The thresholds were chosen on these same photos, "
        "so the clean row is too optimistic; the honest numbers are in the calibration report.\n"
        "- No strength, threshold or limit was tuned on this table, and none should be.\n"
        "- The noise check itself was added after an earlier version of this table showed that 122 "
        "of 306 noisy disasters were called NORMAL. So the noise row shows whether the repair "
        "works on the problem it was made for. It is not independent evidence.\n"
        "- Real smoke, night or camera shake can look different from this simple damage.",
    ]  # fmt: skip
    if warning:
        sections.insert(2, f"**Warning:** {warning}")
    return "\n\n".join(sections) + "\n"


def robustness(root: Path) -> None:
    """Run all conditions on validation and write the report."""
    predictor = load_predictor(root)
    val = select_split(read_table(root / SPLIT_CSV, made_by="split --threshold N"), "val")
    check_raw_files(val, root)
    print(f"Testing {len(DESCRIPTIONS)} conditions on {len(val)} validation photos...")
    results = measure_conditions(predictor, val, root)
    write_text(build_report(results, predictor.warning), root / REPORT)
    print(f"Done. Report: {root / REPORT}")


def main(argv: list[str] | None = None) -> int:
    args = make_parser("Test the demo rule on damaged photos.").parse_args(argv)
    return run_command(lambda: robustness(args.root))


if __name__ == "__main__":
    sys.exit(main())
