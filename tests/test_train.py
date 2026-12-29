"""Tests for the data side, the model and the training loop. Dummy images, CPU, no downloads."""

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import dummy_image, save
from PIL import Image

from skyrescue.data.common import CLASSES, SPLIT_CSV, DataError, file_hash, write_table
from skyrescue.train import run as run_module
from skyrescue.train.dataset import (
    PhotoDataset,
    balanced_sampler,
    make_loaders,
    plain_transform,
    seeded_generator,
    select_split,
    train_transform,
)
from skyrescue.train.metrics import always_normal, compute_metrics
from skyrescue.train.model import build_model
from skyrescue.train.prepare import main as prepare_main
from skyrescue.train.prepare import prepare, processed_path
from skyrescue.train.run import (
    CHECKPOINT_FILE,
    DONE_FILE,
    SETTINGS,
    make_config,
    run_all,
    smoke_folder,
)

IMAGES_PER_SPLIT = {"train": 4, "val": 2, "test": 1}
TINY = {"max_epochs": 1, "batch_size": 8, "workers": 0}


@pytest.fixture
def project(tmp_path):
    """A project with a few prepared images per class and split."""
    rows = []
    for class_index, class_name in enumerate(CLASSES):
        for split, count in IMAGES_PER_SPLIT.items():
            for number in range(count):
                path = f"data/raw/aider/{class_name}/{split}_{number}.png"
                image = dummy_image(100 * class_index + 10 * len(split) + number)
                save(image, tmp_path / path)
                rows.append(
                    {
                        "path": path,
                        "class": class_name,
                        "split": split,
                        "sha256": file_hash(tmp_path / path, "sha256"),
                        "is_synthetic": "false",
                    }
                )
    write_table(pd.DataFrame(rows), tmp_path / SPLIT_CSV)
    prepare(tmp_path)
    return tmp_path


@pytest.fixture
def table(project):
    return pd.read_csv(project / SPLIT_CSV, dtype=str)


# --- prepare --------------------------------------------------------------------------


def test_prepare_saves_rgb_copies_with_shorter_side_256(project, table):
    for path in table["path"]:
        with Image.open(project / processed_path(path)) as image:
            assert image.mode == "RGB"
            assert min(image.size) == 256


def test_prepare_applies_exif_rotation(project, table):
    path = project / table["path"][0]
    exif = Image.Exif()
    exif[0x0112] = 6  # "turn me 90 degrees"
    Image.new("RGB", (80, 40)).save(path, exif=exif)
    table.loc[0, "sha256"] = file_hash(path, "sha256")
    write_table(table, project / SPLIT_CSV)
    copy = project / processed_path(table["path"][0])
    copy.unlink()
    prepare(project)
    with Image.open(copy) as image:
        assert image.size == (256, 512)


def test_prepare_stops_on_changed_and_missing_files(project, table, capsys):
    save(dummy_image(999), project / table["path"][0])
    (project / table["path"][1]).unlink()
    assert prepare_main(["--root", str(project)]) == 1
    output = capsys.readouterr().out
    assert f"sha256 is different: {table['path'][0]}" in output
    assert f"missing: {table['path'][1]}" in output


def test_prepare_can_be_repeated(project, table, capsys):
    (project / processed_path(table["path"][0])).unlink()
    prepare(project)
    assert "1 copies saved" in capsys.readouterr().out


# --- dataset --------------------------------------------------------------------------


def test_test_split_is_locked(project, table):
    with pytest.raises(DataError, match="locked"):
        select_split(table, "test")
    with pytest.raises(DataError, match="locked"):
        PhotoDataset(table, "test", project, plain_transform())
    assert len(PhotoDataset(table, "test", project, plain_transform(), allow_test=True)) == 5


def test_no_code_in_the_package_unlocks_test():
    package = run_module.Path(run_module.__file__).parents[1]
    for file in package.rglob("*.py"):
        assert "allow_test=True" not in file.read_text(encoding="utf-8"), file


def test_labels_follow_the_class_order(project, table):
    dataset = PhotoDataset(table, "val", project, plain_transform())
    names = [CLASSES[label] for label in dataset.labels]
    assert names == dataset.rows["class"].tolist()
    assert CLASSES == ["collapsed_building", "fire", "flood", "traffic", "normal"]


def test_synthetic_images_are_allowed_in_train_only(table):
    table.loc[table["split"] == "train", "is_synthetic"] = "true"
    assert len(select_split(table, "train")) == 20
    table["is_synthetic"] = "true"
    with pytest.raises(DataError, match="train only"):
        select_split(table, "val")


def test_sampler_draws_classes_equally():
    labels = [0] * 50 + [1] * 50 + [2] * 50 + [3] * 50 + [4] * 4800
    drawn = [labels[index] for index in balanced_sampler(labels, seeded_generator(0), len(labels))]
    assert len(drawn) == len(labels)
    shares = np.bincount(drawn) / len(drawn)
    assert shares == pytest.approx([0.2] * 5, abs=0.03)


def test_plain_transform_has_no_randomness_and_augmentation_has():
    image = dummy_image(1).resize((300, 256))
    assert torch.equal(plain_transform()(image), plain_transform()(image))
    assert torch.equal(train_transform("A")(image), plain_transform()(image))
    augment = train_transform("B")
    assert augment(image).shape == (3, 224, 224)
    assert not torch.equal(augment(image), augment(image))


def test_arms_differ_only_in_the_training_transforms(project, table):
    config_a, config_b = (make_config(arm, 42, "hash", SETTINGS, True, False) for arm in "AB")
    different = {key for key in config_a if config_a[key] != config_b[key]}
    assert different == {"arm", "train_transform"}

    train_a, val_a = make_loaders(table, project, "A", 42, 8, 0)
    train_b, val_b = make_loaders(table, project, "B", 42, 8, 0)
    assert list(train_a.sampler) == list(train_b.sampler)
    assert repr(val_a.dataset.transform) == repr(val_b.dataset.transform)
    assert repr(train_a.dataset.transform) != repr(train_b.dataset.transform)


# --- model ----------------------------------------------------------------------------


def test_model_gives_five_values_and_is_fully_trainable():
    model = build_model(weights=None)
    assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 5)
    assert all(parameter.requires_grad for parameter in model.parameters())


def test_model_can_overfit_a_tiny_batch():
    """If five images cannot be learned by heart, the training code is broken."""
    torch.manual_seed(0)
    images = torch.stack([plain_transform()(dummy_image(seed)) for seed in range(5)])
    batch = [(images, torch.arange(5))]
    model = build_model(weights=None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    device = torch.device("cpu")
    losses = [
        run_module.train_one_epoch(model, batch, optimizer, scaler, device) for _ in range(20)
    ]
    assert losses[-1] < 0.1 < losses[0]


# --- metrics --------------------------------------------------------------------------


def test_metrics_match_a_hand_calculated_example():
    # collapsed 0, fire 1, flood 2, traffic 3, normal 4
    true = [0, 1, 2, 2, 3, 4, 4, 4, 4]
    predicted = [0, 1, 2, 4, 3, 4, 4, 4, 2]
    metrics = compute_metrics(true, predicted)
    # Flood: 1 of 2 found, 1 of 2 flood predictions right. Normal: 3 of 4 on both.
    assert metrics["per_class"]["flood"] == {
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "images": 2,
    }
    assert metrics["macro_f1"] == pytest.approx((1 + 1 + 0.5 + 1 + 0.75) / 5)
    assert metrics["mean_recall"] == pytest.approx((1 + 1 + 0.5 + 1 + 0.75) / 5)
    assert metrics["flood_recall"] == 0.5
    assert metrics["false_alarm_rate"] == 0.25


def test_always_normal():
    metrics = always_normal(np.array([0, 1, 2, 3, 4, 4, 4, 4]))
    # Normal: precision 4/8, recall 1, so F1 = 2/3. All other classes score 0.
    assert metrics["macro_f1"] == pytest.approx(2 / 3 / 5)
    assert metrics["mean_recall"] == pytest.approx(0.2)
    assert metrics["flood_recall"] == 0
    assert metrics["false_alarm_rate"] == 0


# --- run ------------------------------------------------------------------------------


def test_rerun_skips_finished_and_restarts_unfinished(project, tmp_path, capsys):
    out = tmp_path / "runs"
    run_all(project, out, ["A", "B"], [1], pretrained=False, settings=TINY)
    assert "Longest remaining time" in capsys.readouterr().out
    finished_time = (out / "A_seed1" / DONE_FILE).stat().st_mtime_ns

    (out / "B_seed1" / DONE_FILE).unlink()
    (out / "B_seed1" / CHECKPOINT_FILE).write_text("half a file")
    run_all(project, out, ["A", "B"], [1], pretrained=False, settings=TINY)
    output = capsys.readouterr().out
    assert "A_seed1: already finished, skipped." in output
    assert "Run 1 of 1: B_seed1" in output
    assert (out / "A_seed1" / DONE_FILE).stat().st_mtime_ns == finished_time
    assert (out / "B_seed1" / DONE_FILE).exists()
    torch.load(out / "B_seed1" / CHECKPOINT_FILE, weights_only=True)

    with pytest.raises(DataError, match="max_epochs"):
        run_all(project, out, ["A"], [1], pretrained=False, settings={**TINY, "max_epochs": 2})


def test_best_epoch_is_kept_and_training_stops_early(project, tmp_path, monkeypatch):
    """Scripted scores: epoch 2 is the best, then four epochs without improvement."""
    scores = iter([0.1, 0.5, 0.4, 0.5, 0.3, 0.2, 0.9])
    real = compute_metrics

    def scripted(true, predicted):
        return {**real(true, predicted), "macro_f1": next(scores)}

    monkeypatch.setattr(run_module, "compute_metrics", scripted)
    out = tmp_path / "runs"
    settings = {**TINY, "max_epochs": 15}
    run_all(project, out, ["A"], [1], pretrained=False, settings=settings)
    folder = out / "A_seed1"
    assert len(pd.read_csv(folder / "history.csv")) == 6
    assert run_module.read_json(folder / "metrics.json")["best_epoch"] == 2

    # The saved model must be the one that made the saved predictions.
    table = pd.read_csv(project / SPLIT_CSV, dtype=str)
    model = build_model(weights=None)
    model.load_state_dict(torch.load(folder / CHECKPOINT_FILE, weights_only=True))
    val_loader = make_loaders(table, project, "A", 1, 8, 0)[1]
    probabilities = run_module.predict(model, val_loader, torch.device("cpu"))[1]
    saved = pd.read_csv(folder / "val_predictions.csv")
    saved_probabilities = saved[[f"prob_{name}" for name in CLASSES]].to_numpy()
    assert saved_probabilities == pytest.approx(probabilities, abs=1e-5)


def test_smoke_run_goes_to_its_own_folder(project, tmp_path):
    out = tmp_path / "runs"
    run_all(project, out, ["A"], [1], smoke=True, pretrained=False, settings=TINY)
    assert not out.exists()
    assert (smoke_folder(out) / "A_seed1" / DONE_FILE).exists()
