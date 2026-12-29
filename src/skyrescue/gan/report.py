"""Summarise the GAN attempts in reports/gan_summary.md. Contains numbers and charts, no photos.

Run with: python -m skyrescue.gan.report --out FOLDER
"""

import sys
from pathlib import Path

import matplotlib
import pandas as pd

from skyrescue.data.common import (
    DataError,
    make_parser,
    markdown_table,
    run_command,
    write_table,
    write_text,
)
from skyrescue.data.inspect import load_image
from skyrescue.demo.quality import measure_quality
from skyrescue.gan.common import (
    ATTEMPTS,
    CHOICE_FILE,
    DONE_FILE,
    FAKE_DIR,
    LOSSES_FILE,
    REVIEW_FILE,
    SESSIONS_FILE,
    SYNTHETIC_FILE,
    WATCH_FILE,
    attempt_folder,
    read_finished_config,
)
from skyrescue.gan.data import read_gan_photos
from skyrescue.gan.generate import read_synthetic
from skyrescue.gan.review import MOST_REJECTED
from skyrescue.gan.watch import find_warnings
from skyrescue.train.prepare import processed_path
from skyrescue.train.report import FIGURES_DIR, GRID, INK, QUIET_INK, save_figure
from skyrescue.train.run import read_json

matplotlib.use("Agg")  # draw to a file; no window, so it also works on Colab and in CI
import matplotlib.pyplot as plt  # noqa: E402

SUMMARY_MD = Path("reports/gan_summary.md")
SPLIT_SYNTHETIC_CSV = Path("splits") / SYNTHETIC_FILE
NOT_RUN = "not run yet"
SMOOTHING = 500  # steps; single steps jump up and down too much to see anything
MEASURES = ["sharpness", "noise", "brightness", "contrast"]
# Both limits were fixed before the first training.
BLUR_LIMIT = 0.5  # fakes have less than half the sharpness of real floods
NOISE_LIMIT = 2.0  # fakes have more than twice the noise of real floods
PANELS = [
    ("Fooling the judges", ["gan_flood", "gan_normal"]),
    ("Judges", ["discriminator_flood", "discriminator_normal"]),
    ("There and back again", ["cycle_flood", "cycle_normal"]),
    ("Leave it as it is", ["identity_flood", "identity_normal"]),
]
COLOURS = {"flood": "#257de0", "normal": "#f47230"}  # still different for colour-blind readers


# --- 1. Measure -----------------------------------------------------------------------


def median_quality(files: list[Path]) -> dict[str, float]:
    """Return the middle value of each measurement. A few extreme photos cannot move it."""
    measured = pd.DataFrame([measure_quality(load_image(file)) for file in files])
    return measured[MEASURES].median().to_dict()


def compare_quality(root: Path, folder: Path) -> dict[str, dict]:
    """Measure real floods, fakes and the photos that the fakes were made from."""
    _, _, floods = read_gan_photos(root)
    table = read_synthetic(root, folder)
    groups = {
        "real floods": [root / processed_path(path) for path in floods["path"]],
        "fakes": [folder / FAKE_DIR / Path(path).name for path in table["path"]],
        "their originals": [root / processed_path(path) for path in table["parent_image"]],
    }
    return {name: {"photos": len(files), **median_quality(files)} for name, files in groups.items()}


def find_quality_warnings(quality: dict[str, dict]) -> list[str]:
    """Warn if blur or noise alone could tell a fake from a real flood."""
    real, fake = quality["real floods"], quality["fakes"]
    danger = "A classifier could learn this artefact instead of the water."
    warnings = []
    if fake["sharpness"] < BLUR_LIMIT * real["sharpness"]:
        warnings.append(
            f"The fakes are clearly blurrier than real floods (median sharpness "
            f"{fake['sharpness']:.0f} against {real['sharpness']:.0f}). {danger}"
        )
    if fake["noise"] > NOISE_LIMIT * real["noise"]:
        warnings.append(
            f"The fakes are clearly noisier than real floods (median noise {fake['noise']:.2f} "
            f"against {real['noise']:.2f}). {danger}"
        )
    return warnings


# --- 2. Read one attempt --------------------------------------------------------------


def read_attempt(root: Path, out: Path, attempt: int) -> dict:
    """Collect all results of one attempt. A step that was not done yet stays None."""
    folder = attempt_folder(out, attempt)

    def read_if_there(name: str) -> dict | None:
        return read_json(folder / name) if (folder / name).is_file() else None

    has_fakes = (folder / SYNTHETIC_FILE).is_file()
    return {
        "attempt": attempt,
        "config": read_finished_config(folder),
        "sessions": read_json(folder / SESSIONS_FILE)["sessions"],
        "losses": pd.read_csv(folder / LOSSES_FILE),
        "watch": pd.read_csv(folder / WATCH_FILE),
        "choice": read_if_there(CHOICE_FILE),
        "review": read_if_there(REVIEW_FILE),
        "quality": compare_quality(root, folder) if has_fakes else None,
    }


def find_all_warnings(result: dict) -> list[str]:
    """Collect everything that a reader must know before trusting the pictures."""
    warnings = []
    for row in result["watch"].to_dict("records"):
        for text in find_warnings(row["variety"], row["change"]):
            warnings.append(f"Step {row['step']}: {text}")
    if result["quality"]:
        warnings += find_quality_warnings(result["quality"])
    if result["review"] and result["review"]["times_replaced"]:
        warnings.append(
            f"The saved review was changed {result['review']['times_replaced']} time(s)."
        )
    for key in ("git_commit", "python", "torch", "torchvision", "gpu"):
        values = sorted({session[key] for session in result["sessions"]})
        if len(values) > 1:
            warnings.append(f"The training sessions used different {key}: {', '.join(values)}.")
    return warnings


# --- 3. Chart -------------------------------------------------------------------------


def draw_losses(losses: pd.DataFrame, title: str, path: Path) -> None:
    """Draw every loss as a moving average, flood and normal in the same colours everywhere."""
    smooth = losses.rolling(min(SMOOTHING, len(losses)), min_periods=1).mean()
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for axis, (name, columns) in zip(axes.flat, PANELS, strict=True):
        for column in columns:
            kind = column.split("_")[1]
            axis.plot(
                losses["step"],
                smooth[column],
                color=COLOURS[kind],
                linestyle="-" if kind == "flood" else "--",
                linewidth=2,
                label=f"{kind} side",
            )
        axis.set_title(name, color=INK)
        axis.set_xlabel("step", color=QUIET_INK)
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", color=GRID)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(colors=QUIET_INK)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    figure.suptitle(f"{title}, average over {SMOOTHING} steps", color=INK)
    save_figure(figure, path)


# --- 4. Text --------------------------------------------------------------------------


def describe_review(review: dict | None) -> str:
    if review is None:
        return f"Review: {NOT_RUN}."
    result = "passes" if review["passed"] else "fails"
    return (
        f"**This attempt {result}.** Rejected: {len(review['rejected'])} of {review['reviewed']} "
        f"({review['reject_rate']:.1%}). The rule was fixed before the training: at most "
        f"{MOST_REJECTED:.0%} may be rejected."
    )


def describe_choice(choice: dict | None) -> str:
    if choice is None:
        return f"Snapshot: {NOT_RUN}."
    return (
        f"Snapshot: step {choice['snapshot']}, chosen by a person from grids of train photos, "
        f"before any classifier saw a fake. Reason: {choice['reason']}"
    )


def quality_table(quality: dict[str, dict] | None) -> str:
    if quality is None:
        return f"Generation: {NOT_RUN}."
    rows = [
        [name, values["photos"], *(f"{values[measure]:.2f}" for measure in MEASURES)]
        for name, values in quality.items()
    ]
    return markdown_table(["median of", "photos", *MEASURES], rows)


def describe_attempt(result: dict) -> list[str]:
    """Write the part of the report about one attempt."""
    config, attempt = result["config"], result["attempt"]
    change = "with differentiable augmentation" if config["augment"] else "as first planned"
    warnings = find_all_warnings(result)
    return [
        f"## Attempt {attempt}, {change}",
        describe_review(result["review"]),
        describe_choice(result["choice"]),
        "### Warnings",
        "\n".join(f"- {warning}" for warning in warnings) or "None.",
        "### Are the fakes as sharp as real floods?",
        quality_table(result["quality"]),
        "### Losses",
        f"![Losses of attempt {attempt}](figures/gan_losses_attempt{attempt}.png)",
        "They show whether the training was stable, not whether the pictures are good.",
        "### Variety and change of the 12 grid photos",
        markdown_table(
            ["step", "variety of the fakes", "average pixel change"],
            [
                [int(row["step"]), f"{row['variety']:.0%}", f"{row['change']:.1%}"]
                for row in result["watch"].to_dict("records")
            ],
        ),
        "### Settings",
        markdown_table(["setting", "value"], [[key, value] for key, value in config.items()]),
        "### Training sessions",
        markdown_table(
            ["after step", "commit", "Python", "torch", "GPU"],
            [
                [item["after_step"], item["git_commit"], item["python"], item["torch"], item["gpu"]]
                for item in result["sessions"]
            ],
        ),
    ]


def describe_outcome(results: list[dict]) -> str:
    """Say in one sentence where the whole part stands."""
    last = results[-1]
    if last["review"] is None:
        return f"Attempt {last['attempt']} is trained. Its review: {NOT_RUN}."
    if last["review"]["passed"]:
        return (
            f"Attempt {last['attempt']} passed the review. Its fakes may be used in the experiment."
        )
    if last["attempt"] == ATTEMPTS[-1]:
        return (
            "Both attempts failed the review. There is no third attempt. This GAN could not make "
            "good enough flood photos from 50 real ones."
        )
    return "Attempt 1 failed the review. One last attempt with augmentation is allowed."


def build_summary(results: list[dict]) -> str:
    """Put all attempts in one file, so a failed first attempt cannot be forgotten."""
    sections = [
        "# GAN: summary",
        "Written by `python -m skyrescue.gan.report`. Do not edit by hand.",
        "Only train photos were used. No classifier has seen a fake yet.",
        f"**{describe_outcome(results)}**",
    ]
    for result in results:
        sections += describe_attempt(result)
    sections += [
        "## How to read this",
        "- One person made the review and could see which picture was the fake.\n"
        "- Good looks do not prove that the fakes help a classifier. That is tested next.\n"
        "- Variety: how much the fakes differ from each other, compared with their originals.\n"
        "- Sharpness: how strongly the edges vary. Noise also makes this number larger.",
    ]
    return "\n\n".join(sections) + "\n"


def report(root: Path, out: Path) -> None:
    """Write the summary and the charts. A table that passed the review also goes to splits/."""
    attempts = [n for n in ATTEMPTS if (attempt_folder(out, n) / DONE_FILE).is_file()]
    if not attempts:
        raise DataError(f"No finished training found in {out}.")
    results = [read_attempt(root, out, attempt) for attempt in attempts]
    for result in results:
        name = f"gan_losses_attempt{result['attempt']}.png"
        title = f"Losses of attempt {result['attempt']}"
        draw_losses(result["losses"], title, root / FIGURES_DIR / name)
    write_text(build_summary(results), root / SUMMARY_MD)
    print(f"Written: {root / SUMMARY_MD}")
    last = results[-1]
    if last["review"] and last["review"]["passed"]:
        table = read_synthetic(root, attempt_folder(out, last["attempt"]))
        write_table(table, root / SPLIT_SYNTHETIC_CSV)
        print(f"Written: {root / SPLIT_SYNTHETIC_CSV}")


def main(argv: list[str] | None = None) -> int:
    parser = make_parser("Summarise the GAN attempts.")
    parser.add_argument(
        "--out", type=Path, required=True, help="GAN folder; it holds attempt1 and attempt2"
    )
    args = parser.parse_args(argv)
    return run_command(lambda: report(args.root, args.out))


if __name__ == "__main__":
    sys.exit(main())
