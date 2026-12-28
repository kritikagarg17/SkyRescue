"""Tests for Sprint 3 part 1: the fixed flood photos, arms B50 and B20, and their report."""

import json

import numpy as np
import pandas as pd
import pytest
from conftest import dummy_image, save
from test_report import ENVIRONMENT, write_fake_run

from skyrescue.data import few_floods as few_module
from skyrescue.data.common import (
    CLASSES,
    FEW_FLOODS_CSV,
    SPLIT_CSV,
    DataError,
    file_hash,
    write_table,
)
from skyrescue.data.few_floods import choose_few_floods, read_few_floods, save_few_floods
from skyrescue.train import few_floods_report as report_module
from skyrescue.train.dataset import keep_few_floods, make_loaders, select_split
from skyrescue.train.few_floods_report import METRICS_CSV, SEEDS, SUMMARY_MD, decide, report
from skyrescue.train.prepare import processed_path
from skyrescue.train.run import SETTINGS, make_config, run_all, smoke_folder

PROJECT = few_module.Path(__file__).parents[1]


def make_split() -> pd.DataFrame:
    """60 train flood groups, ten of them with a near-copy, and a few photos of everything else."""
    rows = []

    def add(name, split, group, synthetic="false"):
        path = f"data/raw/aider/{name}/{split}_{len(rows)}.png"
        rows.append([path, name, split, f"hash{len(rows)}", group, synthetic])

    for number in range(60):
        for _ in range(2 if number < 10 else 1):
            add("flood", "train", f"flood{number}")
    add("flood", "train", "synthetic", "true")
    for name in CLASSES:
        for split, count in (("train", 6), ("val", 4), ("test", 2)):
            for number in range(count if name != "flood" or split != "train" else 0):
                add(name, split, f"{name}_{split}_{number}")
    return pd.DataFrame(
        rows, columns=["path", "class", "split", "sha256", "group_id"] + ["is_synthetic"]
    )


@pytest.fixture
def project(tmp_path):
    """A project with the split and the list of few floods, but without photos."""
    write_table(make_split(), tmp_path / SPLIT_CSV)
    save_few_floods(tmp_path)
    return tmp_path


@pytest.fixture
def table(project):
    return pd.read_csv(project / SPLIT_CSV, dtype=str)


@pytest.fixture
def few(project, table):
    return read_few_floods(project, table)


# --- the list -------------------------------------------------------------------------


def check_list(few, split):
    rows = split.set_index("path").loc[few["path"]]
    assert len(few) == 50
    assert set(rows["split"]) == {"train"}
    assert set(rows["class"]) == {"flood"}
    assert set(rows["is_synthetic"]) == {"false"}
    assert rows["group_id"].is_unique


def test_list_is_real_train_floods_one_per_group(few, table):
    check_list(few, table)


def test_committed_list_is_the_one_seed_42_gives():
    """The real file: correct, and not edited by hand. It holds no photos, so tests may read it."""
    split = pd.read_csv(PROJECT / SPLIT_CSV, dtype=str, keep_default_na=False)
    few = read_few_floods(PROJECT, split)
    check_list(few, split)
    assert few["path"].tolist() == choose_few_floods(split)["path"].tolist()


def test_list_is_never_replaced_without_force(project, capsys):
    path = project / FEW_FLOODS_CSV
    before = path.read_bytes()
    assert few_module.main(["--root", str(project)]) == 1
    assert "already exists" in capsys.readouterr().out
    assert few_module.main(["--root", str(project), "--force"]) == 0
    assert path.read_bytes() == before  # same seed, same choice


def test_too_few_groups_is_an_error(table):
    with pytest.raises(DataError, match="needed"):
        choose_few_floods(table[~table["group_id"].isin([f"flood{n}" for n in range(20)])])


@pytest.mark.parametrize("damage", ["val", "other class", "same group", "short"])
def test_wrong_list_is_refused(project, table, few, damage):
    if damage == "short":
        few = few.iloc[:49]
    else:
        if damage == "same group":
            twins = table[table["group_id"] == "flood0"]
            new = twins.iloc[[0, 1]]
        elif damage == "val":
            new = table[(table["class"] == "flood") & (table["split"] == "val")].iloc[[0]]
        else:
            new = table[(table["class"] == "fire") & (table["split"] == "train")].iloc[[0]]
        for place, row in enumerate(new.to_dict("records")):
            for column in ("path", "class", "split", "sha256", "group_id"):
                few.loc[place, column] = row[column]
    write_table(few, project / FEW_FLOODS_CSV)
    with pytest.raises(DataError, match="is wrong"):
        read_few_floods(project, table)


# --- the arms -------------------------------------------------------------------------


def test_twenty_are_inside_fifty_and_nothing_else_changes(table, few):
    def floods(rows):
        return set(rows[(rows["split"] == "train") & (rows["class"] == "flood")]["path"])

    fifty, twenty = keep_few_floods(table, few, 50), keep_few_floods(table, few, 20)
    assert floods(fifty) == set(few["path"])
    assert floods(twenty) == set(few["path"].iloc[:20])
    assert floods(twenty) < floods(fifty)
    for kept in (fifty, twenty):
        removed = set(table["path"]) - set(kept["path"])
        assert removed == floods(table) - floods(kept)


@pytest.mark.parametrize(("arm", "count"), [("B50", 50), ("B20", 20)])
def test_loader_has_only_listed_floods_and_the_old_epoch_size(project, table, few, arm, count):
    for path in table["path"]:  # the loader only checks that the files exist
        (project / processed_path(path)).parent.mkdir(parents=True, exist_ok=True)
        (project / processed_path(path)).touch()
    train, val = make_loaders(table, project, arm, 42, 8, 0, few)
    rows = train.dataset.rows
    assert set(rows[rows["class"] == "flood"]["path"]) == set(few["path"].iloc[:count])

    all_train = select_split(table, "train")
    train_b, val_b = make_loaders(table, project, "B", 42, 8, 0)
    assert len(train.sampler) == len(train_b.sampler) == len(all_train)
    assert repr(train.dataset.transform) == repr(train_b.dataset.transform)
    assert val.dataset.files == val_b.dataset.files

    # Many epochs, because one short epoch says little about equal shares.
    drawn = [train.dataset.labels[index] for _ in range(100) for index in train.sampler]
    assert np.bincount(drawn) / len(drawn) == pytest.approx([0.2] * 5, abs=0.03)

    with pytest.raises(DataError, match="needs the list"):
        make_loaders(table, project, arm, 42, 8, 0)


def test_configs_of_a_and_b_are_exactly_the_old_ones():
    """Written out by hand from Sprint 1. If this fails, the finished runs are no longer valid."""
    old = {
        "arm": "B",
        "train_transform": {
            "name": "random augmentation",
            "crop_scale": [0.7, 1.0],
            "flip": 0.5,
            "degrees": 10,
            "brightness": 0.2,
            "contrast": 0.2,
            "saturation": 0.2,
        },
        "seed": 42,
        "split_sha256": "hash",
        "classes": ["collapsed_building", "fire", "flood", "traffic", "normal"],
        "model": "resnet18",
        "weights": "ResNet18_Weights.IMAGENET1K_V1",
        "shorter_side": 256,
        "crop": 224,
        "optimizer": "AdamW",
        "loss": "cross-entropy without class weights",
        "sampler": "classes drawn equally, with replacement",
        "max_epochs": 15,
        "patience": 4,
        "batch_size": 32,
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "workers": 2,
        "smoke": False,
    }
    old_a = old | {"arm": "A", "train_transform": {"name": "resize and center crop"}}
    assert make_config("B", 42, "hash", SETTINGS, True, False, "few") == old
    assert make_config("A", 42, "hash", SETTINGS, True, False, "few") == old_a
    new = make_config("B50", 42, "hash", SETTINGS, True, False, "few")
    assert new == old | {"arm": "B50", "train_floods": 50, "few_floods_sha256": "few"}


def test_smoke_run_trains_both_new_arms(tmp_path):
    """From the split file to finished runs, on dummy photos."""
    split = make_split()
    split = split[split["split"] != "test"]
    write_table(split, tmp_path / SPLIT_CSV)
    save_few_floods(tmp_path)
    for number, path in enumerate(split["path"]):
        save(dummy_image(number), tmp_path / processed_path(path))
    out = tmp_path / "runs"
    settings = {"batch_size": 32, "workers": 0}
    run_all(tmp_path, out, ["B50", "B20"], [42], smoke=True, pretrained=False, settings=settings)
    for arm in ("B50", "B20"):
        folder = smoke_folder(out) / f"{arm}_seed42"
        assert (folder / "done").exists()
        config = json.loads((folder / "config.json").read_text())
        assert config["few_floods_sha256"] == file_hash(tmp_path / FEW_FLOODS_CSV, "sha256")


# --- the decision ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("b50", "b20", "expected"),
    [
        (95, 95, "B50"),  # exactly 5 points is enough
        (90, 100, "B50"),  # 50 wins, whatever B20 did
        (96, 95, "B20"),
        (96, 96, "no clear gap"),
        (110, 105, "no clear gap"),  # better than B is not a gap
    ],
)
def test_every_outcome_of_the_rule(b50, b20, expected):
    assert decide({"B": 100, "B50": b50, "B20": b20}, 100) == expected


def test_rule_on_the_real_number_of_floods():
    """B found 222 of 3 x 79 = 237 floods, so 5 points are 11.85 photos: 12 is enough, 11 is not."""
    assert decide({"B": 222, "B50": 210, "B20": 222}, 237) == "B50"
    assert decide({"B": 222, "B50": 211, "B20": 222}, 237) == "no clear gap"


# --- the report -----------------------------------------------------------------------


def write_runs(project, arm, missed, seeds=SEEDS, **environment):
    """Write finished runs that call the first `missed` flood photos normal."""
    split = pd.read_csv(project / SPLIT_CSV, dtype=str)
    val = select_split(split, "val")
    val = pd.concat([val[val["class"] == "flood"], val[val["class"] != "flood"]])
    val = val.sort_index()
    folder = project / ("sprint1" if arm == "B" else "sprint3")
    for seed in seeds:
        run = write_fake_run(folder, val, arm, seed, wrong=0, **environment)
        config = make_config(
            arm,
            seed,
            file_hash(project / SPLIT_CSV, "sha256"),
            SETTINGS,
            True,
            False,
            file_hash(project / FEW_FLOODS_CSV, "sha256"),
        )
        (run / "config.json").write_text(json.dumps(config))
        predictions = pd.read_csv(run / "val_predictions.csv")
        floods = predictions.index[predictions["true_class"] == "flood"][:missed]
        predictions.loc[floods, "predicted_class"] = "normal"
        write_table(predictions, run / "val_predictions.csv")


def make_report(project):
    report(project, project / "sprint1", project / "sprint3")
    return (project / SUMMARY_MD).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("b50", "b20", "expected"),
    [(1, 2, "**Use 50 flood photos.**"), (0, 1, "**Use 20 flood"), (0, 0, "**No clear gap.**")],
)
def test_complete_report(project, b50, b20, expected):
    for arm, missed in (("B", 0), ("B50", b50), ("B20", b20)):
        write_runs(project, arm, missed)
    before = {p: p.read_bytes() for p in (project / "sprint1").rglob("*") if p.is_file()}
    text = make_report(project)
    assert "## Warnings\n\nNone." in text
    assert expected in text
    assert f"| B20 | 3 | {3 * b20} | 0 | 0 | 0 | {3 * b20} |" in text
    assert "1/4 = 25.0 percentage points" in text
    assert "Three seeds are few" in text
    assert len(pd.read_csv(project / METRICS_CSV)) == 9
    charts = {path.name for path in (project / "reports/figures").iterdir()}
    assert charts == {"few_floods_metrics.png", "few_floods_missed.png"}
    after = {p: p.read_bytes() for p in (project / "sprint1").rglob("*") if p.is_file()}
    assert after == before


def test_missing_runs_stop_the_decision_but_not_the_report(project):
    write_runs(project, "B", 0)
    write_runs(project, "B50", 3, seeds=[42])
    text = make_report(project)
    assert "INCOMPLETE: 5 of 9 runs are missing: B50_seed43, B50_seed44, B20_seed42" in text
    assert "Not decided yet" in text
    assert "**Use" not in text
    assert "| B20 | 0 of 3 | not run yet |" in text


@pytest.mark.parametrize("key", ["few_floods_sha256", "split_sha256", "learning_rate"])
def test_other_settings_stop_the_decision(project, key):
    for arm in ("B", "B50", "B20"):
        write_runs(project, arm, 0)
    path = project / "sprint3" / "B50_seed42" / "config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {key: "other"}))
    assert "Not decided yet" in make_report(project)


def test_different_versions_give_a_warning(project):
    write_runs(project, "B", 0)
    write_runs(project, "B50", 0, torch="other")
    write_runs(project, "B20", 0, torch="other")
    text = make_report(project)
    assert "different values for torch" in text
    assert "**No clear gap.**" in text


def test_code_changes_are_described_honestly(monkeypatch):
    runs = [
        {"arm": arm, "environment": {**ENVIRONMENT, "git_commit": commit}}
        for arm, commit in (("B", "old"), ("B50", "new"))
    ]

    def answer(since_b, since_check):
        monkeypatch.setattr(
            report_module,
            "changed_files",
            lambda old, new: since_b if old == "old" else since_check,
        )
        return report_module.describe_code_changes(runs)

    assert "No training file changed" in answer([], [])
    assert "does not affect" in answer(["run.py"], [])
    assert "not known" in answer(["run.py"], ["model.py"])
    assert "could not be checked" in answer(["run.py"], None)
    assert "Could not check with git" in answer(None, None)
