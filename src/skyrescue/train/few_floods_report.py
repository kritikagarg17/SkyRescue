"""Do few flood photos hurt? Compare arm B with B50 and B20 and apply the rule of docs/SPRINT3.md.

Run with: python -m skyrescue.train.few_floods_report --baseline-runs SPRINT1 --runs SPRINT3
"""

import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from skyrescue.data.common import (
    CLASSES,
    FEW_FLOODS_CSV,
    SPLIT_CSV,
    file_hash,
    make_parser,
    markdown_table,
    read_table,
    run_command,
    write_table,
    write_text,
)
from skyrescue.data.few_floods import read_few_floods
from skyrescue.train.dataset import FEW_FLOOD_ARMS, select_split
from skyrescue.train.metrics import FLOOD
from skyrescue.train.report import (
    FIGURES_DIR,
    GRID,
    INK,
    QUIET_INK,
    find_environment_warnings,
    find_setting_warnings,
    load_runs,
    save_figure,
)

matplotlib.use("Agg")  # draw to a file; no window, so it also works on Colab and in CI
import matplotlib.pyplot as plt  # noqa: E402

SUMMARY_MD = Path("reports/few_floods_summary.md")
METRICS_CSV = Path("reports/few_floods_metrics.csv")
METRICS_PNG = "few_floods_metrics.png"
MISSED_PNG = "few_floods_missed.png"
COLOUR = "#257de0"

# The rule was written down before any B50 or B20 run. Do not change these after seeing a result.
ARMS = ["B", "B50", "B20"]
SEEDS = [42, 43, 44]
MIN_GAP_POINTS = 5

METRIC_NAMES = {
    "flood_recall": "flood recall",
    "flood_precision": "flood precision",
    "macro_f1": "macro-F1",
    "false_alarm_rate": "false-alarm rate",
}

# Every file that can change the result of a run.
TRAINING_FILES = [
    "src/skyrescue/train/dataset.py",
    "src/skyrescue/train/run.py",
    "src/skyrescue/train/model.py",
    "src/skyrescue/train/metrics.py",
    "src/skyrescue/train/prepare.py",
    "src/skyrescue/data/common.py",
    "src/skyrescue/data/inspect.py",
    "src/skyrescue/data/few_floods.py",
]
# At this commit arms A and B gave the same results as the Sprint 1 code. See docs/SPRINT3.md.
CHECKED_COMMIT = "945789dbebaba42bc891a92bae8b8e06e2db4a4f"


# --- 1. The decision ------------------------------------------------------------------


def decide(found: dict[str, int], floods: int) -> str:
    """Apply the rule: 50 photos if B50 is far enough below B, otherwise 20 if B20 is.

    `found` holds the floods found by each arm over all three seeds, `floods` how many there were.
    Whole photos are compared instead of decimals, so rounding can never change the answer.
    """
    for arm in ("B50", "B20"):
        if 100 * (found["B"] - found[arm]) >= MIN_GAP_POINTS * floods:
            return arm
    return "no clear gap"


def describe_decision(runs: list[dict], problems: list[str]) -> str:
    """Say what the rule decides, or why it cannot decide yet."""
    if problems:
        return "**Not decided yet.** The rule needs all nine runs with matching settings."
    found = {
        arm: sum(int(run["confusion"][FLOOD, FLOOD]) for run in runs if run["arm"] == arm)
        for arm in ARMS
    }
    floods = sum(int(run["confusion"][FLOOD].sum()) for run in runs if run["arm"] == "B")
    counts = ", ".join(
        f"{arm} {number} of {floods} ({number / floods:.1%})" for arm, number in found.items()
    )
    gaps = " and ".join(
        f"{arm} {100 * (found['B'] - found[arm]) / floods:.1f} points" for arm in ("B50", "B20")
    )
    result = decide(found, floods)
    if result in FEW_FLOOD_ARMS:
        text = f"**Use {FEW_FLOOD_ARMS[result]} flood photos.** {result} is far enough below B."
    else:
        text = "**No clear gap.** Discuss this before building a GAN."
    return f"{text}\n\nFloods found over three seeds: {counts}.\n\nBelow arm B: {gaps}."


# --- 2. Are the runs comparable? ------------------------------------------------------


def find_blocking_problems(runs: list[dict], missing: list[str], root: Path) -> list[str]:
    """List what makes the comparison invalid. With any of these the rule must not decide."""
    problems = []
    if missing:
        problems.append(
            f"INCOMPLETE: {len(missing)} of {len(ARMS) * len(SEEDS)} runs are missing: "
            f"{', '.join(missing)}. The averages use only the finished runs."
        )
    problems += find_setting_warnings(runs, ("train_floods", "few_floods_sha256"))
    split_hash = file_hash(root / SPLIT_CSV, "sha256")
    few_hash = file_hash(root / FEW_FLOODS_CSV, "sha256")
    for run in runs:
        if run["config"]["split_sha256"] != split_hash:
            problems.append(f"{run['name']} was trained with another split file.")
        if run["arm"] in FEW_FLOOD_ARMS and run["config"]["few_floods_sha256"] != few_hash:
            problems.append(f"{run['name']} was trained with another list of flood photos.")
    return problems


def changed_files(old: str, new: str) -> list[str] | None:
    """Ask git which training files differ between two commits. None means it cannot tell."""
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", old, new, "--", *(f":/{f}" for f in TRAINING_FILES)],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.split()


def describe_code_changes(runs: list[dict]) -> str:
    """Say whether B and the new arms were trained by the same code.

    B is older. If its training code behaved differently, a gap could come from that instead of
    from the number of flood photos.
    """

    def commits(new_arms: bool) -> list[str]:
        chosen = [run for run in runs if (run["arm"] in FEW_FLOOD_ARMS) == new_arms]
        return sorted({run["environment"]["git_commit"] for run in chosen})

    lines = []
    for new in commits(new_arms=True):
        for old in commits(new_arms=False):
            changed = changed_files(old, new)
            if changed is None:
                lines.append(
                    f"- Could not check with git: B used `{old}`, the new arms used `{new}`."
                )
            elif not changed:
                lines.append(f"- No training file changed between `{old}` and `{new}`.")
            else:
                lines.append(
                    f"- Changed between `{old}` (B) and `{new}` (new arms): {', '.join(changed)}. "
                    + describe_check(new)
                )
    return "\n".join(lines) or "Not checked: runs are missing."


def describe_check(commit: str) -> str:
    """Say if our comparison of old and new code still covers the code that was used."""
    later = changed_files(CHECKED_COMMIT, commit)
    if later == []:
        return (
            "This does not affect the result of arm B: old and new code gave identical results for "
            "arms A and B on dummy photos, on one processor. See `docs/SPRINT3.md`."
        )
    if later is None:
        return "It could not be checked whether this affects results."
    return (
        f"Changed again after our comparison of old and new code: {', '.join(later)}. "
        "So it is not known whether this affects results."
    )


# --- 3. Tables ------------------------------------------------------------------------


def read_metric(run: dict, name: str) -> float:
    if name == "flood_precision":
        return run["metrics"]["per_class"]["flood"]["precision"]
    return run["metrics"][name]


def missed_as(run: dict) -> dict[str, int]:
    """Count what the missed floods of one run were called instead."""
    row = run["confusion"][FLOOD]
    return {name: int(row[i]) for i, name in enumerate(CLASSES) if i != FLOOD}


def missed_in_arm(runs: list[dict], arm: str) -> dict[str, int]:
    """Add up the missed floods of one arm over its runs."""
    counts = [missed_as(run) for run in runs if run["arm"] == arm]
    return {name: sum(item[name] for item in counts) for name in CLASSES if name != "flood"}


def result_rows(runs: list[dict]) -> list:
    """Show the mean with the smallest and largest value, because three seeds are few."""
    rows = []
    for arm in ARMS:
        chosen = [run for run in runs if run["arm"] == arm]
        cells = ["not run yet"] * len(METRIC_NAMES)
        if chosen:
            columns = [[read_metric(run, name) for run in chosen] for name in METRIC_NAMES]
            cells = [f"{np.mean(v):.3f} ({min(v):.3f} to {max(v):.3f})" for v in columns]
        rows.append([arm, f"{len(chosen)} of {len(SEEDS)}", *cells])
    return rows


def missed_rows(runs: list[dict]) -> list:
    rows = []
    for arm in ARMS:
        number = sum(run["arm"] == arm for run in runs)
        counts = missed_in_arm(runs, arm)
        cells = [sum(counts.values()), *counts.values()]
        rows.append([arm, number, *(cells if number else ["not run yet"] * len(cells))])
    return rows


def metrics_table(runs: list[dict]) -> pd.DataFrame:
    """One row per run, with everything the report is made from."""
    return pd.DataFrame(
        [
            {"arm": run["arm"], "seed": run["seed"], "best_epoch": run["best_epoch"]}
            | {name: read_metric(run, name) for name in METRIC_NAMES}
            | {"floods": int(run["confusion"][FLOOD].sum())}
            | {"floods_found": int(run["confusion"][FLOOD, FLOOD])}
            | {f"missed_as_{name}": count for name, count in missed_as(run).items()}
            for run in runs
        ]
    )


# --- 4. Charts ------------------------------------------------------------------------


def clean_axis(axis: plt.Axes, title: str) -> None:
    axis.set_title(title, color=INK)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(colors=QUIET_INK)


def draw_metrics(runs: list[dict], path: Path) -> None:
    """Draw every run as a dot and the mean as a line, so the spread stays visible."""
    figure, axes = plt.subplots(1, 4, figsize=(13, 4), layout="constrained")
    for axis, (name, title) in zip(axes, METRIC_NAMES.items(), strict=True):
        for place, arm in enumerate(ARMS):
            values = [read_metric(run, name) for run in runs if run["arm"] == arm]
            if not values:
                continue
            mean = np.mean(values)
            axis.plot([place - 0.22, place + 0.22], [mean, mean], color=INK, linewidth=2)
            axis.plot(
                [place] * len(values), values, "o", color=COLOUR, markersize=8, markeredgecolor="w"
            )
            axis.annotate(f"{mean:.3f}", (place + 0.26, mean), color=INK, va="center", fontsize=9)
        clean_axis(axis, title)
        axis.set_xticks(range(len(ARMS)), ARMS)
        axis.set_xlim(-0.5, len(ARMS) - 0.2)
        axis.grid(axis="y", color=GRID)
    figure.suptitle(
        "Validation results. Dot: one seed. Line and number: mean. The scales do not start at 0.",
        color=INK,
    )
    save_figure(figure, path)


def draw_missed(runs: list[dict], path: Path) -> None:
    """Draw what the missed floods were called, one panel per arm on the same scale."""
    figure, axes = plt.subplots(1, len(ARMS), figsize=(13, 3.4), layout="constrained")
    longest = max(1, *(max(missed_in_arm(runs, arm).values()) for arm in ARMS))
    for axis, arm in zip(axes, ARMS, strict=True):
        number = sum(run["arm"] == arm for run in runs)
        counts = missed_in_arm(runs, arm)
        names = [name.replace("_", " ") for name in counts]
        clean_axis(axis, f"{arm}, {number} run(s)" if number else f"{arm}: not run yet")
        bars = axis.barh(names, counts.values(), color=COLOUR, height=0.6)
        if number:
            axis.bar_label(bars, padding=3, color=INK)
        axis.invert_yaxis()
        axis.set_xlim(0, 1.15 * longest)  # the same for all arms, with room for the numbers
        axis.xaxis.get_major_locator().set_params(integer=True)
        axis.set_xlabel("missed floods, all runs together", color=QUIET_INK)
        axis.grid(axis="x", color=GRID)
    figure.suptitle("What missed floods were called instead", color=INK)
    save_figure(figure, path)


# --- 5. Report ------------------------------------------------------------------------


def build_summary(runs: list[dict], problems: list[str]) -> str:
    """Put the decision, all numbers and the limits of the experiment in one file."""
    warnings = problems + find_environment_warnings(runs)
    floods = int(runs[0]["confusion"][FLOOD].sum())
    others = [name for name in CLASSES if name != "flood"]
    environment = ("git_commit", "python", "torch", "torchvision", "gpu")
    sections = [
        "# Few flood photos: summary",
        "Written by `python -m skyrescue.train.few_floods_report`. Do not edit by hand.",
        "All numbers are from the validation split. The test split is locked until Sprint 4.",
        "## Warnings",
        "\n".join(f"- {warning}" for warning in warnings) or "None.",
        "## Decision",
        f"The rule was fixed before training: use 50 photos if B50 finds at least {MIN_GAP_POINTS} "
        "percentage points fewer floods than B. Otherwise use 20 if B20 does. Otherwise there is "
        "no clear gap.",
        describe_decision(runs, problems),
        "## Results per arm",
        "Mean over the seeds, with the smallest and largest value in brackets.",
        markdown_table(["arm", "runs", *METRIC_NAMES.values()], result_rows(runs)),
        f"![Results per arm](figures/{METRICS_PNG})",
        "- Arm B: random augmentation and all flood photos in train. B50 and B20: the same, with "
        "only 50 or 20 flood photos.\n"
        "- False-alarm rate: normal photos predicted as any disaster. Lower is better.\n"
        f"- One flood photo is 1/{floods} = {100 / floods:.1f} percentage points of flood recall.\n"
        "- Three seeds are few. They show how much the training varies by luck, but not how much "
        "the choice of the 50 photos matters: that choice was made only once.\n"
        "- The best epoch was chosen on these same photos, so the scores are a little too good.",
        "## What missed floods were called",
        "Counts over all finished runs of an arm. The same photo can be missed in several runs.",
        markdown_table(["arm", "runs", "missed", *others], missed_rows(runs)),
        f"![What missed floods were called](figures/{MISSED_PNG})",
        "## Was the training code the same?",
        "Arm B was trained in Sprint 1, at an older commit, and was not trained again.",
        describe_code_changes(runs),
        "## Runs",
        markdown_table(
            ["run", "best epoch", "epochs", "commit", "Python", "torch", "torchvision", "GPU"],
            [
                [run["name"], run["best_epoch"], len(run["history"])]
                + [run["environment"][key] for key in environment]
                for run in runs
            ],
        ),
    ]
    return "\n\n".join(sections) + "\n"


def report(root: Path, baseline_dir: Path, runs_dir: Path) -> None:
    """Read arm B from Sprint 1 and the new arms, without changing any run, then write the files."""
    split = read_table(root / SPLIT_CSV, made_by="split --threshold N")
    read_few_floods(root, split)
    val = select_split(split, "val")
    runs, missing = load_runs(baseline_dir, val, ["B"], SEEDS)
    new_runs, new_missing = load_runs(runs_dir, val, list(FEW_FLOOD_ARMS), SEEDS)
    runs, missing = runs + new_runs, missing + new_missing
    problems = find_blocking_problems(runs, missing, root)

    write_text(build_summary(runs, problems), root / SUMMARY_MD)
    write_table(metrics_table(runs), root / METRICS_CSV)
    draw_metrics(runs, root / FIGURES_DIR / METRICS_PNG)
    draw_missed(runs, root / FIGURES_DIR / MISSED_PNG)
    for warning in problems + find_environment_warnings(runs):
        print(f"WARNING: {warning}")
    print(describe_decision(runs, problems))
    print(f"Done: {len(runs)} runs. Report: {root / SUMMARY_MD}")


def main(argv: list[str] | None = None) -> int:
    parser = make_parser("Compare arm B with B50 and B20.")
    parser.add_argument(
        "--baseline-runs", type=Path, required=True, help="the Sprint 1 folder with arm B"
    )
    parser.add_argument("--runs", type=Path, required=True, help="the folder with B50 and B20")
    args = parser.parse_args(argv)
    return run_command(lambda: report(args.root, args.baseline_runs, args.runs))


if __name__ == "__main__":
    sys.exit(main())
