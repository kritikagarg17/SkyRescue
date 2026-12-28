"""Tests for the training report. The run folders are written by hand, so no training is needed."""

import numpy as np
import pandas as pd
import pytest

from skyrescue.data.common import CLASSES, SPLIT_CSV, DataError, write_table
from skyrescue.train.report import FIGURES_DIR, METRICS_CSV, SUMMARY_MD, main, report
from skyrescue.train.run import RESULT_FILES, SETTINGS, make_config, prediction_table, write_json

ENVIRONMENT = {
    "git_commit": "abc",
    "python": "3.12",
    "torch": "2.9",
    "torchvision": "0.24",
    "gpu": "Tesla T4",
}


def write_fake_run(runs_dir, val, arm, seed, wrong=1, smoke=False, **environment):
    """Write a finished run whose first `wrong` images are called normal by mistake."""
    folder = runs_dir / f"{arm}_seed{seed}"
    folder.mkdir(parents=True)
    predicted = np.array([CLASSES.index(name) for name in val["class"]])
    predicted[:wrong] = CLASSES.index("normal")
    probabilities = np.full((len(val), 5), 0.05)
    probabilities[np.arange(len(val)), predicted] = 0.8
    history = {"epoch": [1, 2], "train_loss": [1, 0.5], "val_loss": [1, 0.8]}
    history |= {"val_macro_f1": [0.5, 0.9], "seconds": [1, 1]}

    for name in [*RESULT_FILES, "done"]:
        (folder / name).write_text("x")
    write_json(make_config(arm, seed, "hash", SETTINGS, True, smoke), folder / "config.json")
    write_json({**ENVIRONMENT, **environment}, folder / "environment.json")
    write_json({"best_epoch": 2}, folder / "metrics.json")
    write_table(pd.DataFrame(history), folder / "history.csv")
    write_table(prediction_table(val, probabilities, predicted), folder / "val_predictions.csv")
    return folder


@pytest.fixture
def val(tmp_path):
    """Four validation images per class, collapsed_building first."""
    names = [name for name in CLASSES for _ in range(4)]
    table = pd.DataFrame({"path": [f"p{i}.jpg" for i in range(20)], "class": names})
    table["split"], table["is_synthetic"] = "val", "false"
    write_table(table, tmp_path / SPLIT_CSV)
    return table


def test_complete_report(tmp_path, val):
    for arm in "AB":
        for seed, wrong in ((1, 0), (2, 2)):
            write_fake_run(tmp_path / "runs", val, arm, seed, wrong)
    report(tmp_path, tmp_path / "runs", ["A", "B"], [1, 2])
    text = (tmp_path / SUMMARY_MD).read_text()
    assert "## Warnings\n\nNone." in text
    # Seed 1 is perfect. Seed 2 misses 2 of 4 collapsed buildings, so its mean recall is 0.9.
    assert "0.950 (0.900 to 1.000)" in text
    assert "1/4 = 0.250" in text
    assert "| p0.jpg | collapsed_building | normal | 0.800 | A_seed2 | 2 of 4 |" in text
    assert text.count("| p0.jpg |") == 1
    assert len(pd.read_csv(tmp_path / METRICS_CSV)) == 5
    charts = {path.name for path in (tmp_path / FIGURES_DIR).iterdir()}
    assert charts == {"confusion_A.png", "confusion_B.png", "learning_curves.png"}


def test_missing_runs_are_named(tmp_path, val):
    write_fake_run(tmp_path / "runs", val, "A", 1)
    (write_fake_run(tmp_path / "runs", val, "A", 2) / "done").unlink()
    report(tmp_path, tmp_path / "runs", ["A", "B"], [1, 2])
    text = (tmp_path / SUMMARY_MD).read_text()
    assert "INCOMPLETE: 3 of 4 runs are missing: A_seed2, B_seed1, B_seed2" in text
    assert "| A | 1 of 2 |" in text
    assert "| B | 0 of 2 | not run yet |" in text


@pytest.mark.parametrize("key", ["git_commit", "python", "torch", "torchvision", "gpu"])
def test_different_environments_give_a_warning(tmp_path, val, key):
    write_fake_run(tmp_path / "runs", val, "A", 1)
    write_fake_run(tmp_path / "runs", val, "B", 1, **{key: "other"})
    report(tmp_path, tmp_path / "runs", ["A", "B"], [1])
    text = (tmp_path / SUMMARY_MD).read_text()
    assert f"different values for {key}" in text
    assert "other: B_seed1" in text


def test_smoke_runs_and_empty_folders_are_refused(tmp_path, val):
    arguments = ["--root", str(tmp_path), "--runs", str(tmp_path / "runs"), "--seeds", "1"]
    assert main(arguments) == 1  # no runs at all
    write_fake_run(tmp_path / "runs", val, "A", 1, smoke=True)
    with pytest.raises(DataError, match="smoke"):
        report(tmp_path, tmp_path / "runs", ["A"], [1])
    assert not (tmp_path / SUMMARY_MD).exists()
