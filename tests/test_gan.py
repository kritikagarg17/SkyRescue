"""Tests for the CycleGAN on tiny dummy photos and tiny networks, without a GPU."""

import re
import shutil
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import dummy_image, save
from PIL import Image

from skyrescue.data.common import (
    FEW_FLOODS_CSV,
    SPLIT_CSV,
    DataError,
    file_hash,
    read_table,
    write_table,
)
from skyrescue.data.few_floods import save_few_floods
from skyrescue.gan import apply as apply_module
from skyrescue.gan.choose import choose
from skyrescue.gan.common import (
    CHECKPOINT_FILE,
    DONE_FILE,
    FAKE_DIR,
    FLOODABLE_CSV,
    LOSSES_FILE,
    REVIEW_FILE,
    SHEET_DIR,
    SYNTHETIC_FILE,
    WATCH_FILE,
    attempt_folder,
    grid_path,
    snapshot_path,
)
from skyrescue.gan.data import (
    NORMAL_STREAM,
    AllowedPhotos,
    TrainingPieces,
    choose_normals,
    photo_for_step,
    read_gan_photos,
    to_image,
    to_tensor,
)
from skyrescue.gan.generate import (
    check_synthetic,
    choose_parents,
    copy_to_project,
    fakes_needed,
    generate,
)
from skyrescue.gan.losses import (
    FakePool,
    augment,
    discriminator_loss,
    judge_loss,
    learning_rate,
    picture_loss,
)
from skyrescue.gan.networks import Discriminator, Generator, repaint
from skyrescue.gan.report import SPLIT_SYNTHETIC_CSV, SUMMARY_MD, find_quality_warnings, report
from skyrescue.gan.review import make_sheets, passes, save_review
from skyrescue.gan.space import GIGABYTE, already_written, check_space
from skyrescue.gan.train import LOSS_NAMES, SETTINGS, CycleGan, make_config, smoke_test, train
from skyrescue.gan.watch import find_warnings, measure_fakes
from skyrescue.train.dataset import select_split
from skyrescue.train.prepare import processed_path
from skyrescue.train.run import read_json

PROJECT = Path(__file__).parents[1]
CPU = torch.device("cpu")
TINY = {
    "steps": 6,
    "save_every": 2,
    "snapshots": [4, 6],
    "crop": 32,
    "blocks": 1,
    "width": 4,
    "pool_size": 2,
    "grid_photos": 3,
}
FLOODS, NORMALS, FLOODABLE = 55, 12, 7


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    """Dummy train photos. Validation and test photos do not even exist as files."""
    root = tmp_path_factory.mktemp("gan")
    rows = []

    def add(name: str, split: str, group: str) -> None:
        number = len(rows)
        path = f"data/raw/aider/{name}/photo_{number}.jpg"
        # The hash of a small copy instead of a raw photo is enough here.
        rows.append([path, name, "dummy", split, f"hash{number}", group, "false", ""])
        if split == "train":
            photo = dummy_image(number).crop((0, 0, 50, 41))  # sides that 4 does not divide
            target = root / processed_path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            photo.save(target, quality=95)

    for number in range(FLOODS):
        add("flood", "train", f"flood{number}")
    for number in range(NORMALS):
        add("normal", "train", f"normal{number}")
    add("normal", "train", "normal0")  # a near-copy
    add("normal", "train", "mixed")
    add("fire", "train", "mixed")
    add("fire", "train", "fire")
    for split in ("val", "test"):
        for name in ("normal", "flood"):
            add(name, split, f"{name}_{split}")
    columns = ["path", "class", "source", "split", "sha256", "group_id"]
    columns += ["is_synthetic", "parent_image"]
    write_table(pd.DataFrame(rows, columns=columns), root / SPLIT_CSV)
    save_few_floods(root)
    write_floodable(root, FLOODABLE)
    return root


def write_floodable(root: Path, count: int) -> None:
    """Mark the first normal photos as floodable, as the picking page would."""
    normals = choose_normals(read_table(root / SPLIT_CSV, "split")).head(count)
    table = normals.assign(viewed=count + 2)[["path", "sha256", "group_id", "viewed"]]
    write_table(table, root / FLOODABLE_CSV)


def tiny_train(root: Path, attempt: int = 1, **options) -> Path:
    options = {"settings": TINY, "workers": 0, **options}
    return train(root, root / "gan", attempt, **options)


@pytest.fixture(scope="module")
def trained_template(template, tmp_path_factory) -> Path:
    root = Path(shutil.copytree(template, tmp_path_factory.mktemp("trained") / "project"))
    tiny_train(root)
    return root


@pytest.fixture
def project(template, tmp_path) -> Path:
    return Path(shutil.copytree(template, tmp_path / "project"))


@pytest.fixture
def trained(trained_template, tmp_path) -> Path:
    return Path(shutil.copytree(trained_template, tmp_path / "project"))


@pytest.fixture
def generated(trained) -> Path:
    choose(trained / "gan", 1, 4, "good water on the streets")
    generate(trained, trained / "gan", 1, 4)
    return trained


# --- Only allowed photos --------------------------------------------------------------


def test_real_split_gives_only_allowed_photos():
    split, normals, floods = read_gan_photos(PROJECT)
    few = pd.read_csv(PROJECT / FEW_FLOODS_CSV)
    assert floods["path"].tolist() == few["path"].tolist()
    assert len(floods) == 50
    assert len(normals) == normals["group_id"].nunique() == 2360
    assert set(normals["split"]) == {"train"} and set(normals["class"]) == {"normal"}
    # No normal photo may be a near-copy of any disaster photo.
    disasters = split[split["class"] != "normal"]
    assert not set(normals["group_id"]) & set(disasters["group_id"])


def test_real_split_needs_318_fakes_from_different_groups():
    split, normals, _ = read_gan_photos(PROJECT)
    assert fakes_needed(split) == 318
    parents = choose_parents(normals, 318)
    assert parents["path"].nunique() == parents["group_id"].nunique() == 318
    assert parents.equals(choose_parents(normals, 318))


def test_one_normal_per_group_and_no_mixed_group(template):
    normals = choose_normals(read_table(template / SPLIT_CSV, "split"))
    assert sorted(normals["group_id"]) == sorted(f"normal{number}" for number in range(NORMALS))


def test_every_other_photo_is_refused(template):
    split, normals, floods = read_gan_photos(template)
    photos = AllowedPhotos(template, normals, floods)
    allowed = {*normals["path"], *floods["path"]}
    refused = [path for path in split["path"] if path not in allowed]
    assert refused
    for path in refused:
        with pytest.raises(DataError, match="not allowed"):
            photos.open(path)


def test_training_opens_only_allowed_photos(project, monkeypatch):
    opened = set()
    original = AllowedPhotos.open

    def spy(self, path):
        opened.add(path)
        return original(self, path)

    monkeypatch.setattr(AllowedPhotos, "open", spy)
    tiny_train(project)
    split, normals, floods = read_gan_photos(project)
    assert opened and opened <= {*normals["path"], *floods["path"]}
    assert set(split.set_index("path").loc[sorted(opened), "split"]) == {"train"}


def test_every_photo_is_used_once_per_pass():
    first = [photo_for_step(7, step, 42, NORMAL_STREAM) for step in range(1, 8)]
    second = [photo_for_step(7, step, 42, NORMAL_STREAM) for step in range(8, 15)]
    assert sorted(first) == sorted(second) == list(range(7))
    assert first != second


def test_pieces_depend_only_on_the_step(template):
    _, normals, floods = read_gan_photos(template)
    photos = AllowedPhotos(template, normals, floods)
    whole = TrainingPieces(photos, 42, 32, 1, 10)
    rest = TrainingPieces(photos, 42, 32, 6, 10)
    for one, other in zip(whole[7], rest[2], strict=True):
        assert one.shape == (3, 32, 32)
        assert -1 <= one.min() and one.max() <= 1
        assert torch.equal(one, other)


def test_picture_survives_the_way_through_a_tensor():
    image = dummy_image(1)
    assert np.array_equal(np.asarray(image), np.asarray(to_image(to_tensor(image))))


# --- Networks -------------------------------------------------------------------------


def test_network_shapes_and_parts():
    generator = Generator()
    assert sum(type(layer).__name__ == "ResidualBlock" for layer in generator.modules()) == 6
    assert not any(isinstance(m, torch.nn.ConvTranspose2d) for m in generator.modules())
    piece = torch.zeros(1, 3, 64, 64)
    assert generator(piece).shape == piece.shape
    assert Discriminator()(torch.zeros(1, 3, 192, 192)).shape == (1, 1, 22, 22)


def test_one_judge_answer_sees_70_by_70_pixels():
    """Without instance norm, which looks at the whole picture, count the pixels that matter."""
    judge = Discriminator(width=2)
    layers = [m for m in judge.layers if not isinstance(m, torch.nn.InstanceNorm2d)]
    picture = torch.rand(1, 3, 192, 192, requires_grad=True)
    torch.nn.Sequential(*layers)(picture)[0, 0, 11, 11].backward()
    rows, columns = torch.nonzero(picture.grad[0].abs().sum(dim=0), as_tuple=True)
    assert rows.max() - rows.min() + 1 == 70
    assert columns.max() - columns.min() + 1 == 70


@pytest.mark.parametrize("size", [(41, 50), (40, 48), (43, 33)])
def test_whole_photos_keep_their_size(size):
    assert repaint(Generator(1, 4), torch.zeros(3, *size)).shape == (3, *size)


# --- Losses, pool, learning rate, augmentation ----------------------------------------


def test_simple_losses():
    ones, zeros = torch.ones(1, 1, 2, 2), torch.zeros(1, 1, 2, 2)
    assert judge_loss(ones, 1.0) == 0 and judge_loss(zeros, 1.0) == 1
    assert judge_loss(3 * ones, 1.0) == 4  # squared distance
    assert picture_loss(3 * ones, ones) == 2  # plain distance
    assert discriminator_loss(ones, zeros) == 0
    assert discriminator_loss(zeros, ones) == 1
    assert discriminator_loss(ones, ones) == 0.5


def test_painter_total_uses_the_weights(template):
    torch.manual_seed(0)
    model = CycleGan(make_config(template, 1, {**SETTINGS, **TINY}, False), CPU)
    normal, flood = torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32)
    losses, fake_flood, _ = model.painter_losses(normal, flood)
    assert set(losses) == set(LOSS_NAMES[:7])
    expected = losses["gan_flood"] + losses["gan_normal"]
    expected = expected + 10 * (losses["cycle_normal"] + losses["cycle_flood"])
    expected = expected + 5 * (losses["identity_flood"] + losses["identity_normal"])
    assert losses["generator_total"].item() == pytest.approx(expected.item())
    to_flood, to_normal = model.painters
    assert losses["cycle_normal"] == picture_loss(to_normal(fake_flood), normal)
    assert losses["identity_flood"] == picture_loss(to_flood(flood), flood)


def test_one_step_trains_all_four_networks(template):
    model = CycleGan(make_config(template, 1, {**SETTINGS, **TINY}, False), CPU)
    before = {
        name: [weight.clone() for weight in network.parameters()]
        for name, network in model.networks.items()
    }
    losses = model.train_step(torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32), 1)
    assert len(losses) == len(LOSS_NAMES) and np.isfinite(losses).all()
    for name, network in model.networks.items():
        changed = [
            not torch.equal(old, new)
            for old, new in zip(before[name], network.parameters(), strict=True)
        ]
        assert any(changed), name


def test_loss_that_is_not_finite_stops_clearly(template):
    model = CycleGan(make_config(template, 1, {**SETTINGS, **TINY}, False), CPU)
    broken = torch.full((1, 3, 32, 32), float("nan"))
    with pytest.raises(DataError, match="step 1.*not finite"):
        model.train_step(broken, broken, 1)


def test_pool_fills_up_then_swaps_half_of_the_time():
    pool = FakePool(50, seed=0)
    fakes = [torch.tensor(float(number)) for number in range(1050)]
    returned = [pool.swap(fake) for fake in fakes]
    assert returned[:50] == fakes[:50]
    old = sum(
        not torch.equal(given, fake) for given, fake in zip(returned[50:], fakes[50:], strict=True)
    )
    assert 430 < old < 570
    assert len(pool.fakes) == 50


def test_learning_rate_is_constant_then_falls_to_zero():
    rate = [learning_rate(step, 40_000, 2e-4) for step in (1, 20_000, 20_001, 30_000, 40_000)]
    assert rate[0] == rate[1] == 2e-4
    assert rate[2] < 2e-4
    assert rate[3] == pytest.approx(1e-4)
    assert rate[4] == 0


def test_augmentation_changes_pictures_and_lets_gradients_through():
    torch.manual_seed(0)
    picture = torch.rand(1, 3, 32, 32, requires_grad=True)
    changed = augment(picture)
    assert changed.shape == picture.shape
    assert not torch.equal(changed, picture)
    assert (changed == 0).all(dim=1).any()  # the covered part
    changed.sum().backward()
    assert picture.grad.abs().sum() > 0


def test_only_attempt_2_augments_and_then_everything(template, monkeypatch):
    calls = []
    monkeypatch.setattr("skyrescue.gan.train.augment", lambda x: calls.append(1) or x)
    for attempt, expected in ((1, 0), (2, 6)):  # 2 fakes for the painters, 4 pictures for judges
        calls.clear()
        model = CycleGan(make_config(template, attempt, {**SETTINGS, **TINY}, False), CPU)
        model.train_step(torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32), 1)
        assert len(calls) == expected


# --- Stop and continue ----------------------------------------------------------------


def assert_same(one, other):
    """Compare nested checkpoints exactly."""
    assert type(one) is type(other)
    if isinstance(one, torch.Tensor):
        assert torch.equal(one, other)
    elif isinstance(one, dict):
        assert one.keys() == other.keys()
        for key in one:
            assert_same(one[key], other[key])
    elif isinstance(one, (list, tuple)):
        assert len(one) == len(other)
        for left, right in zip(one, other, strict=True):
            assert_same(left, right)
    else:
        assert one == other


@pytest.mark.parametrize("attempt", [1, 2])  # attempt 2 also draws random numbers in torch
def test_continuing_gives_the_same_result_as_one_run(project, tmp_path, monkeypatch, attempt):
    monkeypatch.setattr("skyrescue.gan.train.check_attempt_allowed", lambda out, attempt: None)
    other = Path(shutil.copytree(project, tmp_path / "other"))
    whole = tiny_train(project, attempt)
    # Step 3 is lost, because the last save was after step 2.
    stopped = tiny_train(other, attempt, stop_at=3)
    assert not (stopped / DONE_FILE).exists()
    tiny_train(other, attempt)

    states = [
        torch.load(folder / CHECKPOINT_FILE, weights_only=True) for folder in (whole, stopped)
    ]
    assert states[0]["step"] == 6
    assert_same(*states)
    for name in (LOSSES_FILE, WATCH_FILE):
        assert (whole / name).read_bytes() == (stopped / name).read_bytes()
    assert pd.read_csv(whole / LOSSES_FILE)["step"].tolist() == [1, 2, 3, 4, 5, 6]


def test_training_writes_everything(trained, capsys):
    folder = attempt_folder(trained / "gan", 1)
    for step in (2, 4, 6):
        assert grid_path(folder, step).is_file()
    assert [path.name for path in sorted((folder / "snapshots").iterdir())] == [
        "step_000004.pt",
        "step_000006.pt",
    ]
    assert not list(folder.rglob("*.part"))
    assert len(read_json(folder / "sessions.json")["sessions"]) == 1
    tiny_train(trained)
    assert "already finished" in capsys.readouterr().out


def test_other_settings_damaged_or_lost_checkpoints_stop_clearly(project):
    folder = tiny_train(project, stop_at=4)
    with pytest.raises(DataError, match="other settings: crop"):
        tiny_train(project, settings={**TINY, "crop": 28})
    checkpoint = folder / CHECKPOINT_FILE
    checkpoint.write_bytes(checkpoint.read_bytes()[:1000])
    with pytest.raises(DataError, match="cannot be read"):
        tiny_train(project)
    checkpoint.unlink()
    with pytest.raises(DataError, match="trash"):
        tiny_train(project)


def test_time_is_measured_and_smoke_is_separate(project, capsys):
    settings = {name: TINY[name] for name in ("crop", "blocks", "width", "grid_photos")}
    folder = smoke_test(project, project / "gan", 1, settings)
    assert folder == project / "gan_smoke" / "attempt1"
    assert (folder / DONE_FILE).is_file()
    assert not (project / "gan").exists()
    text = capsys.readouterr().out
    assert "seconds for 5 steps. Estimated time left" in text
    assert "Steps 11 to 20" in text  # it really stopped and continued
    with pytest.raises(DataError, match="smoke"):
        choose(project / "gan_smoke", 1, 10, "water covers the flat streets")


# --- Warnings -------------------------------------------------------------------------


def test_collapse_and_lazy_generator_are_noticed():
    originals = [dummy_image(number) for number in range(4)]
    others = [dummy_image(number + 50) for number in range(4)]
    assert find_warnings(**measure_fakes(originals, others)) == []
    collapsed = find_warnings(**measure_fakes(originals, [others[0]] * 4))
    assert len(collapsed) == 1 and "mode collapse" in collapsed[0]
    lazy = find_warnings(**measure_fakes(originals, originals))
    assert len(lazy) == 1 and "lazy generator" in lazy[0]


def test_warnings_for_blurry_and_noisy_fakes():
    real = {"sharpness": 100, "noise": 2}
    fine = {"real floods": real, "fakes": {"sharpness": 50, "noise": 4}}
    bad = {"real floods": real, "fakes": {"sharpness": 49, "noise": 4.1}}
    assert find_quality_warnings(fine) == []
    assert ["blurrier" in w or "noisier" in w for w in find_quality_warnings(bad)] == [True, True]


# --- Choice and generation ------------------------------------------------------------


def test_choice_needs_a_reason_and_is_locked_after_generation(trained):
    out = trained / "gan"
    with pytest.raises(DataError, match="chosen yet"):
        generate(trained, out, 1, 4)
    with pytest.raises(DataError, match="No snapshot 5"):
        choose(out, 1, 5, "reason")
    with pytest.raises(DataError, match="reason"):
        choose(out, 1, 4, " ")
    choose(out, 1, 6, "first idea with good water")
    choose(out, 1, 4, "better water between the houses")
    with pytest.raises(DataError, match="recorded snapshot 4"):
        generate(trained, out, 1, 6)
    generate(trained, out, 1, 4)
    choose(out, 1, 4, "better water between the houses")  # the same again, for "Run all"
    with pytest.raises(DataError, match="locked"):
        choose(out, 1, 6, "nicer fakes")


def test_changed_snapshot_is_refused(trained):
    out = trained / "gan"
    choose(out, 1, 4, "water covers the flat streets")
    shutil.copy(snapshot_path(out / "attempt1", 6), snapshot_path(out / "attempt1", 4))
    with pytest.raises(DataError, match="changed after"):
        generate(trained, out, 1, 4)


def test_fakes_and_their_table(generated):
    split = read_table(generated / SPLIT_CSV, "split")
    folder = generated / "gan" / "attempt1"
    table = pd.read_csv(folder / SYNTHETIC_FILE, dtype=str, keep_default_na=False)
    assert table.columns.tolist() == split.columns.tolist()
    assert len(table) == FLOODS - 50 == 5
    assert table["parent_image"].nunique() == table["group_id"].nunique() == 5
    parents = split.set_index("path").loc[table["parent_image"]]
    assert parents["group_id"].tolist() == table["group_id"].tolist()
    assert set(parents["split"]) == {"train"} and set(parents["class"]) == {"normal"}
    for row in table.to_dict("records"):
        fake = generated / row["path"]
        assert file_hash(fake, "sha256") == row["sha256"]
        with Image.open(fake) as image:
            assert image.format == "JPEG" and image.size == (50, 41)
    # The classifier's code accepts them in train.
    assert (
        len(select_split(pd.concat([split, table]), "train"))
        == (split["split"] == "train").sum() + 5
    )


def test_a_new_computer_gets_the_same_fakes_back(generated):
    shutil.rmtree(generated / "data" / "processed" / "gan")
    generate(generated, generated / "gan", 1, 4)
    table = read_table(generated / "gan" / "attempt1" / SYNTHETIC_FILE, "generate")
    assert all((generated / path).is_file() for path in table["path"])
    folder = generated / "gan" / "attempt1"
    save(dummy_image(1), folder / FAKE_DIR / Path(table["path"][0]).name)
    with pytest.raises(DataError, match="was changed"):
        copy_to_project(table, folder, generated)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("split", "val", "outside train"),
        ("split", "test", "outside train"),
        ("class", "normal", "not called flood"),
        ("is_synthetic", "false", "not marked"),
        ("parent_image", "data/raw/aider/normal/unknown.jpg", "not a real normal photo"),
    ],
)
def test_wrong_synthetic_rows_are_rejected(generated, column, value, message):
    split = read_table(generated / SPLIT_CSV, "split")
    table = read_table(generated / "gan" / "attempt1" / SYNTHETIC_FILE, "generate")
    check_synthetic(table, split)
    table.loc[0, column] = value
    with pytest.raises(DataError, match=message):
        check_synthetic(table, split)
    if value == "val":
        with pytest.raises(DataError, match="train only"):
            select_split(pd.concat([split, table]), "val")


def test_repeated_parent_is_rejected(generated):
    split = read_table(generated / SPLIT_CSV, "split")
    table = read_table(generated / "gan" / "attempt1" / SYNTHETIC_FILE, "generate")
    table.loc[0, ["parent_image", "group_id"]] = table.loc[1, ["parent_image", "group_id"]]
    with pytest.raises(DataError, match="same parent"):
        check_synthetic(table, split)


# --- Review and report ----------------------------------------------------------------


def test_review_rule_is_at_most_half():
    assert passes(50, 100) and not passes(51, 100)
    assert passes(0, 100)


def test_review_then_attempt_2(generated, capsys):
    out = generated / "gan"
    with pytest.raises(DataError, match="needs the review"):
        tiny_train(generated, 2)
    make_sheets(generated, out, 1)
    assert (out / "attempt1" / SHEET_DIR / "sheet_01.jpg").is_file()
    with pytest.raises(DataError, match="Unknown numbers: \\[9\\]"):
        save_review(out, 1, [1, 9])
    save_review(out, 1, [1, 2, 2])
    review = read_json(out / "attempt1" / REVIEW_FILE)
    assert review["reject_rate"] == 0.4 and review["passed"]
    with pytest.raises(DataError, match="passed"):
        tiny_train(generated, 2)
    with pytest.raises(DataError, match="already saved"):
        save_review(out, 1, [1, 2, 3])
    save_review(out, 1, [1, 2, 3], replace=True)
    assert "FAILS" in capsys.readouterr().out
    tiny_train(generated, 2)
    with pytest.raises(DataError, match="final"):
        save_review(out, 1, [], replace=True)
    report(generated, out)
    text = (generated / SUMMARY_MD).read_text(encoding="utf-8")
    assert "Attempt 1, as first planned" in text and "Attempt 2, with diff" in text
    assert "7 of 9 viewed photos" in text and "after seeing attempt 1" in text
    assert "Step 30000" not in text  # these notes belong to the real attempt 1 only
    assert "review was changed 1 time" in text
    assert "Review: not run yet." in text
    assert not (generated / SPLIT_SYNTHETIC_CSV).exists()


def test_report_after_a_passed_review(generated):
    out = generated / "gan"
    make_sheets(generated, out, 1)
    save_review(out, 1, [])
    report(generated, out)
    text = (generated / SUMMARY_MD).read_text(encoding="utf-8")
    assert "**This attempt passes.** Rejected: 0 of 5 (0.0%)" in text
    assert "step 4" in text and "good water" in text
    for name in ("real floods | 50", "fakes | 5", "their originals | 5"):
        assert name in text
    chart = re.search(r"\((figures/.+?)\)", text).group(1)
    assert (generated / "reports" / chart).is_file()
    table = read_table(generated / SPLIT_SYNTHETIC_CSV, "generate")
    check_synthetic(table, read_table(generated / SPLIT_CSV, "split"))


# --- Own photos -----------------------------------------------------------------------


def test_apply_repaints_own_photos_but_no_dataset_photos(trained, tmp_path, monkeypatch):
    monkeypatch.setattr("skyrescue.train.prepare.SHORTER_SIDE", 32)
    out, own, results = trained / "gan", tmp_path / "own", tmp_path / "results"
    choose(out, 1, 4, "water covers the flat streets")
    save(dummy_image(999), own / "holiday.png")
    apply_module.apply(trained, out, 1, own, results)
    assert [path.name for path in results.iterdir()] == ["holiday.png_flood.jpg"]
    with pytest.raises(DataError, match="dataset photo"):
        folder = trained / "data" / "processed" / "aider" / "normal"
        apply_module.apply(trained, out, 1, folder, results)
    split = read_table(trained / SPLIT_CSV, "split")
    split.loc[0, "sha256"] = file_hash(own / "holiday.png", "sha256")
    write_table(split, trained / SPLIT_CSV)
    with pytest.raises(DataError, match="dataset photo"):
        apply_module.apply(trained, out, 1, own, results)


# --- Free space -----------------------------------------------------------------------

Usage = namedtuple("Usage", "total used free")


def drive_with(free: float):
    return lambda path: Usage(15 * GIGABYTE, 0, int(free * GIGABYTE))


def fake_progress(folder: Path, saves: int, checkpoint_gb: float) -> None:
    """Imitate a stopped training. truncate makes a large file without using the disk."""
    folder.mkdir(parents=True)
    with (folder / CHECKPOINT_FILE).open("wb") as file:
        file.truncate(int(checkpoint_gb * GIGABYTE))
    watch = pd.DataFrame({"step": range(saves), "variety": 1.0, "change": 1.0})
    write_table(watch, folder / WATCH_FILE)


def test_a_new_training_needs_8_gb(tmp_path):
    check_space(tmp_path / "new" / "gan", 1, drive_with(8))
    with pytest.raises(DataError, match="Empty trash"):
        check_space(tmp_path / "new" / "gan", 1, drive_with(7.9))


def test_own_files_also_in_the_trash_are_not_asked_for_again(tmp_path):
    folder = tmp_path / "attempt1"
    fake_progress(folder, saves=10, checkpoint_gb=0.25)
    written = already_written(folder) / GIGABYTE
    assert written == pytest.approx(2.5, abs=0.001)  # 1 visible and 9 replaced checkpoints
    check_space(tmp_path, 1, drive_with(5.6))
    with pytest.raises(DataError, match="Not enough"):
        check_space(tmp_path, 1, drive_with(5.4))
    with pytest.raises(DataError, match="Not enough"):
        check_space(tmp_path, 2, drive_with(5.6))  # another attempt starts from zero


def test_space_at_the_end_of_the_training(tmp_path):
    folder = tmp_path / "attempt1"
    fake_progress(folder, saves=19, checkpoint_gb=0.5)
    with pytest.raises(DataError, match="Not enough"):
        check_space(tmp_path, 1, drive_with(0.9))  # there must be room for one more checkpoint
    (folder / DONE_FILE).write_text("now")
    check_space(tmp_path, 1, drive_with(0.1))
