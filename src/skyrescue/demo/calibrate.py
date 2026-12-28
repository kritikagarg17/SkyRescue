"""Choose the view, temperature, thresholds and quality limits. Uses no test photo.

Run with: python -m skyrescue.demo.calibrate
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from skyrescue.data.common import (
    CLASSES,
    SEED,
    SPLIT_CSV,
    file_hash,
    make_parser,
    markdown_table,
    read_table,
    run_command,
    write_text,
)
from skyrescue.data.inspect import load_image
from skyrescue.demo.predictor import (
    ARM,
    MODEL_DIR,
    MODEL_SEED,
    SETTINGS_JSON,
    VIEWS,
    compute_logits,
    load_model,
    make_small,
)
from skyrescue.demo.quality import LIMIT_PERCENTILE, choose_limits, measure_quality
from skyrescue.demo.rules import (
    ALERT_PRECISION,
    ECE_BINS,
    MAX_MISSED,
    MAX_NORMAL_NOT_SURE,
    calibration_error,
    decide,
    decide_plainly,
    fit_rule,
    log_loss,
    measure_rule,
    to_probabilities,
)
from skyrescue.train.dataset import select_split
from skyrescue.train.metrics import compute_metrics
from skyrescue.train.prepare import check_raw_files
from skyrescue.train.report import METRICS_CSV, class_numbers
from skyrescue.train.run import CHECKPOINT_FILE, write_json

REPORT = Path("reports/demo_calibration.md")
FOLDS = 5
MAX_VIEW_LOSS = 0.01
RULE_ROWS = [
    ("Missed disasters (called NORMAL)", "missed"),
    ("Disasters sent to NOT SURE", "disaster_not_sure"),
    ("Disasters with an ALERT of the wrong type", "wrong_type"),
    ("False alarms (normal photos with an ALERT)", "false_alarm"),
    ("Normal photos sent to NOT SURE", "normal_not_sure"),
    ("NOT SURE, all photos", "not_sure"),
    ("Alerts that name the correct class", "alert_precision"),
]


# --- 1. Run the model -----------------------------------------------------------------


def collect_logits(model, rows: pd.DataFrame, root: Path) -> dict[str, np.ndarray]:
    """Run both views on the original photos, because the demo also gets originals."""
    logits = {view: [] for view in VIEWS}
    for number, path in enumerate(rows["path"], start=1):
        small = make_small(load_image(root / path))
        for view in VIEWS:
            logits[view].append(compute_logits(model, small, view))
        if number % 200 == 0:
            print(f"  {number} of {len(rows)}")
    return {view: np.array(values) for view, values in logits.items()}


def choose_view(scores: dict[str, float]) -> str:
    """Prefer the whole photo, because a disaster can be at the edge, unless it costs too much."""
    return "whole" if scores["whole"] >= scores["center"] - MAX_VIEW_LOSS else "center"


def macro_f1(logits: np.ndarray, true: np.ndarray) -> float:
    return compute_metrics(true, logits.argmax(axis=1))["macro_f1"]


# --- 2. Cross-fitting -----------------------------------------------------------------


def make_folds(rows: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Divide validation into five parts that never share a near-duplicate group."""
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    return list(folds.split(rows, rows["class"], rows["group_id"]))


def cross_fit(logits: np.ndarray, true: np.ndarray, rows: pd.DataFrame) -> dict:
    """Measure the way of choosing the rule on photos that did not help to choose it.

    Every photo is measured exactly once, with values fitted on the other four parts.
    """
    probabilities = np.zeros_like(logits)
    status = np.empty(len(true), dtype=object)
    losses = np.zeros(len(true))
    fold_rules = []
    for fit_rows, held_out in make_folds(rows):
        rule = fit_rule(logits[fit_rows], true[fit_rows])
        part = to_probabilities(logits[held_out], rule["temperature"])
        probabilities[held_out] = part
        status[held_out] = decide(part, rule["t_alert"], rule["t_normal"])
        losses[held_out] = log_loss(logits[held_out], true[held_out], rule["temperature"])
        fold_rules.append(rule)
    return {
        "rules": fold_rules,
        "log_loss": float(losses.mean()),
        "calibration_error": calibration_error(probabilities, true),
        "measured": measure_rule(true, probabilities.argmax(axis=1), status),
    }


# --- 3. Report ------------------------------------------------------------------------


def percent(value: float) -> str:
    return "no such photos" if np.isnan(value) else f"{value:.1%}"


def rule_sentences(rule: dict) -> list[str]:
    """Say clearly which limits could not be met."""
    notes = []
    if not rule["alert_limit_met"]:
        notes.append(
            f"No t_alert up to {rule['t_alert']:.2f} made {ALERT_PRECISION:.0%} of the alerts "
            f"correct, so {rule['t_alert']:.2f} is used although the limit is NOT met."
        )
    if not rule["not_sure_limit_met"]:
        notes.append(
            f"Even the lowest t_normal makes more than {MAX_NORMAL_NOT_SURE:.0%} of the normal "
            "photos NOT SURE. The limit is NOT met."
        )
    if not rule["missed_limit_met"]:
        notes.append(
            f"The limit of {MAX_MISSED:.0%} missed disasters is NOT met. Going lower would make "
            f"more than {MAX_NORMAL_NOT_SURE:.0%} of the normal photos NOT SURE, or is not "
            "possible with the thresholds we allow."
        )
    return notes


def class_table(measured: dict) -> str:
    rows = []
    for name in CLASSES:
        item = measured["per_class"][name]
        keys = ("right", "wrong_alert", "called_normal", "not_sure")
        # For normal photos, "called NORMAL" is the right answer and is not listed twice.
        cells = [
            "-" if name == "normal" and key == "called_normal" else percent(item[key])
            for key in keys
        ]
        rows.append([name, item["photos"], *cells])
    return markdown_table(
        ["class", "photos", "right", "wrong ALERT", "called NORMAL", "NOT SURE"], rows
    )


def sprint_1_score(root: Path) -> str:
    """Look up the score of the training run, to notice if a wrong model file was copied."""
    if not (root / METRICS_CSV).is_file():
        return "not available"
    table = pd.read_csv(root / METRICS_CSV, dtype=str)
    row = table[(table["arm"] == ARM) & (table["seed"] == str(MODEL_SEED))]
    return f"{float(row['macro_f1'].iloc[0]):.3f}" if len(row) else "not available"


def build_report(
    settings: dict,
    rule: dict,
    scores: dict[str, float],
    before: dict,
    crossed: dict,
    final: dict,
    plain: dict,
    sprint_1: str,
) -> str:
    """Write the honest numbers first and explain what they cannot show."""
    disasters = plain["disasters"]
    folds = [
        [i, f"{r['temperature']:.2f}", f"{r['t_alert']:.2f}", f"{r['t_normal']:.2f}",
         "yes" if not rule_sentences(r) else "no"]
        for i, r in enumerate(crossed["rules"], start=1)
    ]  # fmt: skip
    notes = rule_sentences(rule)
    sections = [
        "# Demo calibration",
        "Written by `python -m skyrescue.demo.calibrate`. Do not edit by hand.",
        f"Model: {ARM}_seed{MODEL_SEED}. All numbers are from the validation photos. The test "
        "split is locked until Sprint 4.",
        "## Headline: what to expect from the rule",
        "Cross-fitted: temperature and thresholds were chosen on four fifths of the validation "
        "photos and measured on the last fifth, five times. Near-copies always stay together. "
        "The plain rule always takes the top class.",
        markdown_table(
            ["", "our rule", "plain rule"],
            [
                [label, percent(crossed["measured"][key]), percent(plain[key])]
                for label, key in RULE_ROWS
            ],
        ),
        f"Missed disasters: {crossed['measured']['missed_count']} of {disasters} with our rule, "
        f"{plain['missed_count']} of {disasters} with the plain rule. One photo changes this "
        f"share by {1 / disasters:.1%}.",
        "### Per class",
        class_table(crossed["measured"]),
        "Plain rule, for comparison:",
        class_table(plain),
        "### Why these numbers are still slightly too good",
        "- The best epoch of the model was also chosen on these validation photos.\n"
        "- The view was chosen on all validation photos, outside of the cross-fitting.",
        "## The view",
        f"Chosen: **{settings['view']}**. The whole photo is used unless its macro-F1 is more "
        f"than {MAX_VIEW_LOSS} below the center view.",
        markdown_table(["view", "macro-F1"], [[view, f"{scores[view]:.3f}"] for view in VIEWS]),
        f"Sprint 1 score of this model with the center view: {sprint_1}. A small difference is "
        "normal, because the demo reads the original photos and Sprint 1 read small copies. A "
        "large difference would mean that the wrong model file was copied.",
        "## Calibration",
        f"Temperature: {settings['temperature']:.3f}. Above 1 means that the model was too sure "
        "of itself. Lower is better in this table.",
        markdown_table(
            ["", "before", "after, cross-fitted", "after, final value"],
            [
                [name, f"{before[key]:.3f}", f"{crossed[key]:.3f}", f"{final[key]:.3f}"]
                for name, key in (
                    ("log loss", "log_loss"),
                    (f"expected calibration error, {ECE_BINS} bins", "calibration_error"),
                )
            ],
        ),
        "## Final thresholds",
        "Fitted on all validation photos and used by the demo.",
        f"- t_alert: {settings['t_alert']:.2f}\n- t_normal: {settings['t_normal']:.2f}",
        "\n".join(f"- {note}" for note in notes) or "All limits are met on the photos used to fit.",
        "The final values measured on the same photos. This is too optimistic, so do not quote it:",
        markdown_table(
            ["", "final values"],
            [[label, percent(final["measured"][key])] for label, key in RULE_ROWS],
        ),
        "### Values in each part of the cross-fitting",
        "If they differ a lot, the thresholds depend on a few photos.",
        markdown_table(["part", "temperature", "t_alert", "t_normal", "all limits met"], folds),
        "## Photo quality limits",
        f"The {LIMIT_PERCENTILE}st percentile of the training photos. A photo below a limit gets a "
        "warning; its class does not change.",
        markdown_table(
            ["measurement", "limit"],
            [[name, f"{value:.1f}"] for name, value in settings["quality_limits"].items()],
        ),
    ]
    return "\n\n".join(sections) + "\n"


# --- 4. The command -------------------------------------------------------------------


def calibrate(root: Path) -> None:
    """Measure on validation, take the quality limits from train, then save and report."""
    model = load_model(root)
    table = read_table(root / SPLIT_CSV, made_by="split --threshold N")
    val, train = select_split(table, "val"), select_split(table, "train")
    print("Checking the raw photos...")
    check_raw_files(pd.concat([val, train]), root)

    print(f"Running both views on {len(val)} validation photos...")
    true = class_numbers(val["class"])
    all_logits = collect_logits(model, val, root)
    scores = {view: macro_f1(all_logits[view], true) for view in VIEWS}
    view = choose_view(scores)
    logits = all_logits[view]

    crossed = cross_fit(logits, true, val)
    rule = fit_rule(logits, true)
    plain_probabilities = to_probabilities(logits)
    predicted = logits.argmax(axis=1)
    before = {
        "log_loss": log_loss(logits, true),
        "calibration_error": calibration_error(plain_probabilities, true),
    }
    probabilities = to_probabilities(logits, rule["temperature"])
    status = decide(probabilities, rule["t_alert"], rule["t_normal"])
    final = {
        "log_loss": log_loss(logits, true, rule["temperature"]),
        "calibration_error": calibration_error(probabilities, true),
        "measured": measure_rule(true, predicted, status),
    }
    plain = measure_rule(true, predicted, decide_plainly(plain_probabilities))

    print(f"Measuring the quality of {len(train)} training photos...")
    quality = [measure_quality(make_small(load_image(root / path))) for path in train["path"]]
    settings = {
        "model": f"{ARM}_seed{MODEL_SEED}",
        "model_sha256": file_hash(root / MODEL_DIR / CHECKPOINT_FILE, "sha256"),
        "split_sha256": file_hash(root / SPLIT_CSV, "sha256"),
        "classes": CLASSES,
        "view": view,
        "temperature": rule["temperature"],
        "t_alert": rule["t_alert"],
        "t_normal": rule["t_normal"],
        "quality_limits": choose_limits(quality),
    }
    (root / SETTINGS_JSON).parent.mkdir(parents=True, exist_ok=True)
    write_json(settings, root / SETTINGS_JSON)
    report = build_report(
        settings, rule, scores, before, crossed, final, plain, sprint_1_score(root)
    )
    write_text(report, root / REPORT)

    for note in rule_sentences(rule):
        print(f"NOTE: {note}")
    print(
        f"Done: view {view}, temperature {rule['temperature']:.2f}, "
        f"t_alert {rule['t_alert']:.2f}, t_normal {rule['t_normal']:.2f}"
    )
    print(f"Settings: {root / SETTINGS_JSON}")
    print(f"Report: {root / REPORT}")


def main(argv: list[str] | None = None) -> int:
    args = make_parser("Calibrate the demo on validation.").parse_args(argv)
    return run_command(lambda: calibrate(args.root))


if __name__ == "__main__":
    sys.exit(main())
