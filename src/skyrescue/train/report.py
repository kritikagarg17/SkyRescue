"""Summarise the finished runs in tables and charts. Uses validation only.

Run with: python -m skyrescue.train.report --runs FOLDER
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from skyrescue.data.common import (
    CLASSES,
    SPLIT_CSV,
    DataError,
    make_parser,
    markdown_table,
    read_table,
    run_command,
    write_table,
    write_text,
)
from skyrescue.train.dataset import select_split
from skyrescue.train.metrics import (
    HEADLINE_METRICS,
    always_normal,
    compute_metrics,
    count_confusion,
)
from skyrescue.train.run import (
    CONFIG_FILE,
    ENVIRONMENT_FILE,
    HISTORY_FILE,
    METRICS_FILE,
    PREDICTIONS_FILE,
    is_finished,
    read_json,
    run_name,
)

matplotlib.use("Agg")  # draw to a file; no window, so it also works on Colab and in CI
import matplotlib.pyplot as plt  # noqa: E402

SUMMARY_MD = Path("reports/baseline_summary.md")
METRICS_CSV = Path("reports/baseline_metrics.csv")
FIGURES_DIR = Path("reports/figures")
MISTAKES_SHOWN = 20
ARM_COLOURS = {"A": "#257de0", "B": "#f47230"}  # still different for colour-blind readers
INK, QUIET_INK, GRID = "#191919", "#666666", "#e7e7e7"
METRIC_NAMES = {
    "macro_f1": "macro-F1",
    "mean_recall": "mean recall",
    "flood_recall": "flood recall",
    "false_alarm_rate": "false-alarm rate",
}


# --- 1. Read the runs -----------------------------------------------------------------


def load_run(folder: Path, val: pd.DataFrame) -> dict:
    """Read one finished run and recompute its metrics from the saved predictions."""
    config = read_json(folder / CONFIG_FILE)
    if config["smoke"]:
        raise DataError(f"{folder} is a smoke run. Smoke results are never reported.")
    predictions = pd.read_csv(folder / PREDICTIONS_FILE)
    same_images = predictions["path"].tolist() == val["path"].tolist()
    if not same_images or predictions["true_class"].tolist() != val["class"].tolist():
        raise DataError(f"{folder} was not measured on the current validation split.")
    true = class_numbers(predictions["true_class"])
    predicted = class_numbers(predictions["predicted_class"])
    return {
        "name": folder.name,
        "arm": config["arm"],
        "seed": config["seed"],
        "config": config,
        "environment": read_json(folder / ENVIRONMENT_FILE),
        "history": pd.read_csv(folder / HISTORY_FILE),
        "best_epoch": read_json(folder / METRICS_FILE)["best_epoch"],
        "predictions": predictions,
        "confusion": count_confusion(true, predicted),
        "metrics": compute_metrics(true, predicted),
    }


def class_numbers(names: pd.Series) -> np.ndarray:
    return np.array([CLASSES.index(name) for name in names])


def load_runs(
    runs_dir: Path, val: pd.DataFrame, arms: list[str], seeds: list[int]
) -> tuple[list[dict], list[str]]:
    """Load the expected runs, and name the missing ones so nobody averages without them."""
    runs, missing = [], []
    for arm in arms:
        for seed in seeds:
            folder = runs_dir / run_name(arm, seed)
            if is_finished(folder):
                runs.append(load_run(folder, val))
            else:
                missing.append(folder.name)
    if not runs:
        raise DataError(f"No finished runs in {runs_dir}. Run 'python -m skyrescue.train.run'.")
    return runs, missing


# --- 2. Warnings ----------------------------------------------------------------------


def find_environment_warnings(runs: list[dict]) -> list[str]:
    """Warn if runs that are compared came from different code, versions or GPUs.

    Then a difference between the arms could come from that, not from the transforms.
    """
    warnings = []
    for key in ("git_commit", "python", "torch", "torchvision", "gpu"):
        names_by_value = {}
        for run in runs:
            names_by_value.setdefault(run["environment"][key], []).append(run["name"])
        if len(names_by_value) > 1:
            details = "; ".join(
                f"{value}: {', '.join(names)}" for value, names in names_by_value.items()
            )
            warnings.append(f"The runs used different values for {key}. {details}.")
    if any(run["environment"]["git_commit"] == "unknown" for run in runs):
        warnings.append("The git commit of at least one run is unknown.")
    if any(run["environment"]["git_commit"].endswith("+changes") for run in runs):
        warnings.append("At least one run used code that was changed but not committed.")
    return warnings


def find_setting_warnings(runs: list[dict], also_allowed: tuple[str, ...] = ()) -> list[str]:
    """Warn if anything except the arm, its transforms and the seed differs between runs."""
    allowed = {"arm", "train_transform", "seed", *also_allowed}
    first = runs[0]["config"]
    changed = {
        key
        for run in runs
        for key in first.keys() | run["config"].keys()
        if key not in allowed and run["config"].get(key) != first.get(key)
    }
    if not changed:
        return []
    return [f"The runs used different settings: {', '.join(sorted(changed))}. Do not compare them."]


# --- 3. Tables ------------------------------------------------------------------------


def headline_rows(runs: list[dict], arms: list[str], seeds: list[int], baseline: dict) -> list:
    """Show the mean with the smallest and largest value, because three seeds are few."""
    rows = []
    for arm in arms:
        metrics = [run["metrics"] for run in runs if run["arm"] == arm]
        cells = []
        for name in HEADLINE_METRICS:
            values = [item[name] for item in metrics]
            if values:
                cells.append(f"{np.mean(values):.3f} ({min(values):.3f} to {max(values):.3f})")
            else:
                cells.append("not run yet")
        rows.append([arm, f"{len(metrics)} of {len(seeds)}", *cells])
    rows.append(["always normal", "-", *(f"{baseline[name]:.3f}" for name in HEADLINE_METRICS)])
    return rows


def class_rows(all_metrics: list[dict]) -> list:
    """Average precision, recall and F1 per class over the seeds."""
    rows = []
    for name in CLASSES:
        numbers = [metrics["per_class"][name] for metrics in all_metrics]
        means = [np.mean([item[key] for item in numbers]) for key in ("precision", "recall", "f1")]
        rows.append([name, *(f"{value:.3f}" for value in means), numbers[0]["images"]])
    return rows


def mistake_rows(runs: list[dict]) -> list:
    """List the mistakes the models were most sure about. They often reveal a wrong label.

    Every photo appears once, with its most confident mistake. Otherwise one
    difficult photo could fill the table with a row from every run.
    """
    parts = []
    for run in runs:
        table = run["predictions"]
        table = table[table["true_class"] != table["predicted_class"]].copy()
        table["confidence"] = table[[f"prob_{name}" for name in CLASSES]].max(axis=1)
        table["run"] = run["name"]
        parts.append(table)
    mistakes = pd.concat(parts)
    mistakes["times_wrong"] = mistakes.groupby("path")["run"].transform("size")
    mistakes = mistakes.sort_values(["confidence", "path"], ascending=[False, True])
    top = mistakes.drop_duplicates("path").head(MISTAKES_SHOWN)
    return [
        [
            row.path,
            row.true_class,
            row.predicted_class,
            f"{row.confidence:.3f}",
            row.run,
            f"{row.times_wrong} of {len(runs)}",
        ]
        for row in top.itertuples()
    ]


def metrics_table(runs: list[dict], baseline: dict) -> pd.DataFrame:
    """One row per run with every number, for later sprints to compare against."""

    def flatten(metrics: dict) -> dict:
        flat = {name: metrics[name] for name in HEADLINE_METRICS}
        for class_name, numbers in metrics["per_class"].items():
            flat |= {f"{class_name}_{key}": value for key, value in numbers.items()}
        return flat

    rows = [
        {"arm": run["arm"], "seed": run["seed"], "best_epoch": run["best_epoch"]}
        | flatten(run["metrics"])
        for run in runs
    ]
    rows.append({"arm": "always_normal", "seed": "", "best_epoch": ""} | flatten(baseline))
    return pd.DataFrame(rows)


# --- 4. Charts ------------------------------------------------------------------------


def save_figure(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def draw_confusion(confusion: np.ndarray, title: str, path: Path) -> None:
    """Draw counts, coloured by the share of the true class.

    Colouring by count would show only "normal", because it has the most photos.
    """
    shares = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    names = [name.replace("_", "\n") for name in CLASSES]
    figure, axis = plt.subplots(figsize=(7, 6), layout="constrained")
    picture = axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for row in range(len(CLASSES)):
        for column in range(len(CLASSES)):
            axis.text(
                column,
                row,
                f"{confusion[row, column]}\n{shares[row, column]:.0%}",
                ha="center",
                va="center",
                color="white" if shares[row, column] > 0.5 else INK,
            )
    axis.set_xticks(range(len(CLASSES)), names)
    axis.set_yticks(range(len(CLASSES)), names)
    axis.set_xlabel("predicted class")
    axis.set_ylabel("true class")
    axis.set_title(title, color=INK)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0)
    figure.colorbar(picture, label="share of the true class", shrink=0.8)
    save_figure(figure, path)


def draw_learning_curves(runs: list[dict], path: Path) -> None:
    """Draw one line per run. Validation loss rising while train loss falls means overfitting."""
    panels = [
        ("train_loss", "train loss"),
        ("val_loss", "validation loss"),
        ("val_macro_f1", "validation macro-F1"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for axis, (column, title) in zip(axes, panels, strict=True):
        labelled = set()
        for run in runs:
            arm, history = run["arm"], run["history"]
            best = history[history["epoch"] == run["best_epoch"]]
            axis.plot(
                history["epoch"],
                history[column],
                color=ARM_COLOURS[arm],
                linestyle="-" if arm == "A" else "--",
                linewidth=2,
                label=None if arm in labelled else f"arm {arm}, one line per seed",
            )
            axis.plot(
                best["epoch"],
                best[column],
                "o",
                color=ARM_COLOURS[arm],
                markersize=9,
                markeredgecolor="white",
            )
            labelled.add(arm)
        axis.set_title(title, color=INK)
        axis.set_xlabel("epoch", color=QUIET_INK)
        axis.xaxis.get_major_locator().set_params(integer=True)
        axis.grid(axis="y", color=GRID)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(colors=QUIET_INK)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    figure.suptitle("Learning curves. A dot marks the epoch that was kept.", color=INK)
    save_figure(figure, path)


def draw_charts(runs: list[dict], arms: list[str], root: Path) -> None:
    """Draw all charts, and remove an old chart of an arm that now has no runs."""
    folder = root / FIGURES_DIR
    for arm in arms:
        path = folder / f"confusion_{arm}.png"
        matrices = [run["confusion"] for run in runs if run["arm"] == arm]
        if matrices:
            title = f"Arm {arm}: validation photos, summed over {len(matrices)} run(s)"
            draw_confusion(sum(matrices), title, path)
        else:
            path.unlink(missing_ok=True)
    draw_learning_curves(runs, folder / "learning_curves.png")


# --- 5. Report ------------------------------------------------------------------------


def build_summary(
    runs: list[dict],
    missing: list[str],
    arms: list[str],
    seeds: list[int],
    baseline: dict,
) -> str:
    """Put all numbers in one file, with the limits of the experiment next to them."""
    warnings = find_setting_warnings(runs) + find_environment_warnings(runs)
    if missing:
        warnings.insert(
            0,
            f"INCOMPLETE: {len(missing)} of {len(arms) * len(seeds)} runs are missing: "
            f"{', '.join(missing)}. The averages use only the finished runs.",
        )
    flood_images = baseline["per_class"]["flood"]["images"]
    sections = [
        "# Baseline summary",
        "Written by `python -m skyrescue.train.report`. Do not edit by hand.",
        "All numbers are from the validation split. The test split is locked until Sprint 4.",
        "## Warnings",
        "\n".join(f"- {warning}" for warning in warnings) or "None.",
        "## Results per arm",
        "Mean over the seeds, with the smallest and largest value in brackets.",
        markdown_table(
            ["arm", "runs", *(METRIC_NAMES[name] for name in HEADLINE_METRICS)],
            headline_rows(runs, arms, seeds, baseline),
        ),
        "- Arm A: resize and center crop. Arm B: random augmentation. Nothing else differs.\n"
        "- Always normal: a rule that never looks at the photo.\n"
        "- False-alarm rate: normal photos predicted as any disaster. Lower is better.\n"
        f"- One flood photo changes flood recall by 1/{flood_images} = {1 / flood_images:.3f}, "
        "so do not trust smaller differences.\n"
        "- If the ranges of two arms overlap, this experiment does not show a clear winner.\n"
        "- The best epoch was chosen on these same photos, so the scores are a little too good.",
        "## Results per class",
    ]
    for arm in arms:
        metrics = [run["metrics"] for run in runs if run["arm"] == arm]
        sections += [
            f"### Arm {arm}",
            f"Mean over {len(metrics)} run(s)." if metrics else "Not run yet.",
        ]
        if metrics:
            sections.append(
                markdown_table(
                    ["class", "precision", "recall", "F1", "images"], class_rows(metrics)
                )
            )
            sections.append(f"![Confusion matrix of arm {arm}](figures/confusion_{arm}.png)")
    sections += [
        "### Always normal",
        "Precision is undefined for a class that is never predicted. It is counted as 0.",
        markdown_table(["class", "precision", "recall", "F1", "images"], class_rows([baseline])),
        "## Learning curves",
        "![Learning curves](figures/learning_curves.png)",
        "Do not compare the height of train and validation loss: training draws all classes "
        "equally often, validation keeps the real shares. Compare their direction.",
        "## Most confident mistakes",
        f"The {MISTAKES_SHOWN} photos with the most confident wrong prediction. "
        "Each photo is listed once.",
        markdown_table(
            ["photo", "true class", "predicted", "confidence", "run", "runs that got it wrong"],
            mistake_rows(runs),
        ),
        "## Runs",
        markdown_table(
            ["run", "best epoch", "epochs", "commit", "Python", "torch", "torchvision", "GPU"],
            [
                [
                    run["name"],
                    run["best_epoch"],
                    len(run["history"]),
                    *(
                        run["environment"][key]
                        for key in ("git_commit", "python", "torch", "torchvision", "gpu")
                    ),
                ]
                for run in runs
            ],
        ),
    ]
    return "\n\n".join(sections) + "\n"


def report(root: Path, runs_dir: Path, arms: list[str], seeds: list[int]) -> None:
    """Read the runs, then write the summary, the table and the charts."""
    val = select_split(read_table(root / SPLIT_CSV, made_by="split --threshold N"), "val")
    runs, missing = load_runs(runs_dir, val, arms, seeds)
    baseline = always_normal(class_numbers(val["class"]))
    summary = build_summary(runs, missing, arms, seeds, baseline)

    write_text(summary, root / SUMMARY_MD)
    write_table(metrics_table(runs, baseline), root / METRICS_CSV)
    draw_charts(runs, arms, root)
    if missing:
        print(f"WARNING: incomplete. Missing runs: {', '.join(missing)}")
    for warning in find_setting_warnings(runs) + find_environment_warnings(runs):
        print(f"WARNING: {warning}")
    print(f"Done: {len(runs)} runs. Report: {root / SUMMARY_MD}")


def main(argv: list[str] | None = None) -> int:
    parser = make_parser("Summarise the finished training runs.")
    parser.add_argument("--runs", type=Path, required=True, help="the --out folder of the runs")
    parser.add_argument("--arms", nargs="+", choices=list(ARM_COLOURS), default=["A", "B"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args(argv)
    return run_command(lambda: report(args.root, args.runs, args.arms, args.seeds))


if __name__ == "__main__":
    sys.exit(main())
