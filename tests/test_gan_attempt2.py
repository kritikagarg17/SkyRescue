"""Tests for the last GAN attempt: picking floodable photos, its own list, and Kaggle."""

import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import torch
from test_gan import (  # noqa: F401  (the fixtures are used by name)
    FLOODABLE,
    NORMALS,
    PROJECT,
    TINY,
    generated,
    project,
    template,
    tiny_train,
    trained,
    trained_template,
    write_floodable,
)

from skyrescue.data.common import SPLIT_CSV, DataError, read_table, write_table
from skyrescue.gan import floodable, kaggle
from skyrescue.gan.choose import check_reason, choose
from skyrescue.gan.common import (
    CHECKPOINT_FILE,
    CHOICE_FILE,
    CONFIG_FILE,
    DONE_FILE,
    FLOODABLE_CSV,
    REVIEW_FILE,
    SYNTHETIC_FILE,
    attempt_folder,
)
from skyrescue.gan.data import AllowedPhotos, choose_normals, read_gan_photos
from skyrescue.gan.floodable import PROGRESS_JSON, Picker, check_may_write, save_list
from skyrescue.gan.generate import choose_parents, generate, read_synthetic
from skyrescue.gan.report import SUMMARY_MD, UNFILLED_REASON, report
from skyrescue.gan.review import make_sheets, save_review
from skyrescue.gan.train import SETTINGS, make_config, smoke_test, train
from skyrescue.train.run import read_json, write_json

GOOD_REASON = "the water covers the flat streets"


def failed_review(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    review = {"reviewed": 100, "rejected": list(range(1, 52)), "passed": False}
    write_json({**review, "reject_rate": 0.51, "times_replaced": 0}, folder / REVIEW_FILE)
    return folder / REVIEW_FILE


# --- Attempt 1 stays as it was --------------------------------------------------------


def test_attempt_1_needs_no_list_and_has_the_same_settings(project):  # noqa: F811
    (project / FLOODABLE_CSV).unlink()
    _, normals, _ = read_gan_photos(project)
    assert len(normals) == NORMALS
    expected = ["attempt", "augment", *SETTINGS, "split_sha256", "few_floods_sha256", "smoke"]
    assert list(make_config(project, 1, SETTINGS, False)) == expected
    tiny_train(project, 1, stop_at=2)
    with pytest.raises(DataError, match="gan.floodable"):
        make_config(project, 2, SETTINGS, False)


def test_the_example_text_of_attempt_1_still_opens(trained, capsys):  # noqa: F811
    folder = attempt_folder(trained / "gan", 1)
    choose(trained / "gan", 1, 4, GOOD_REASON)
    choice = read_json(folder / CHOICE_FILE)
    write_json({**choice, "reason": UNFILLED_REASON}, folder / CHOICE_FILE)
    generate(trained, trained / "gan", 1, 4)
    choose(trained / "gan", 1, 4, UNFILLED_REASON)
    assert "already chosen" in capsys.readouterr().out
    report(trained, trained / "gan")
    text = (trained / SUMMARY_MD).read_text(encoding="utf-8")
    assert "left in by mistake" in text and "First 34 were rejected" in text


# --- The list decides what attempt 2 sees ---------------------------------------------


def test_attempt_2_uses_only_the_list_everywhere(generated, monkeypatch):  # noqa: F811
    out = generated / "gan"
    failed_review(attempt_folder(out, 1))
    allowed = set(read_table(generated / FLOODABLE_CSV, "floodable")["path"])
    floods = set(read_gan_photos(generated)[2]["path"])
    opened = set()
    original = AllowedPhotos.open
    monkeypatch.setattr(
        AllowedPhotos, "open", lambda self, path: opened.add(path) or original(self, path)
    )
    folder = tiny_train(generated, 2)  # training and grids
    choose(out, 2, 4, GOOD_REASON)
    generate(generated, out, 2, 4)
    assert opened - floods and opened - floods <= allowed
    assert len(allowed) == FLOODABLE
    table = read_synthetic(generated, folder)
    assert set(table["parent_image"]) <= allowed
    # A parent that is a real train normal but not on the list is refused.
    split = read_table(generated / SPLIT_CSV, "split")
    other = choose_normals(split).iloc[-1]
    assert other["path"] not in allowed
    table.loc[0, ["parent_image", "group_id"]] = [other["path"], other["group_id"]]
    write_table(table, folder / SYNTHETIC_FILE)
    with pytest.raises(DataError, match="may not use"):
        read_synthetic(generated, folder)


def test_a_changed_list_stops_attempt_2(generated):  # noqa: F811
    out = generated / "gan"
    failed_review(attempt_folder(out, 1))
    tiny_train(generated, 2, stop_at=4)
    path = generated / FLOODABLE_CSV
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))  # what git may do on Windows
    tiny_train(generated, 2)
    choose(out, 2, 4, GOOD_REASON)
    write_floodable(generated, FLOODABLE + 1)
    with pytest.raises(DataError, match="other settings: floodable_sha256"):
        tiny_train(generated, 2)
    with pytest.raises(DataError, match="changed after attempt 2 started"):
        generate(generated, out, 2, 4)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: t.head(4), "5 are needed"),
        (lambda t: pd.concat([t, t.head(1)]), "there twice"),
        (lambda t: t.assign(sha256="x"), "not allowed normal"),
        (lambda t: t.assign(viewed="3"), "viewed photos is wrong"),
        (lambda t: t.drop(columns="viewed"), "must have the columns"),
    ],
)
def test_wrong_lists_are_refused(project, change, message):  # noqa: F811
    table = change(read_table(project / FLOODABLE_CSV, "floodable"))
    write_table(table, project / FLOODABLE_CSV)
    with pytest.raises(DataError, match=message):
        read_gan_photos(project, attempt=2)


def test_validation_and_test_photos_cannot_get_on_the_list(project):  # noqa: F811
    split = read_table(project / SPLIT_CSV, "split")
    table = read_table(project / FLOODABLE_CSV, "floodable")
    for part in ("val", "test"):
        row = split[(split["split"] == part) & (split["class"] == "normal")].iloc[0]
        table.loc[0, ["path", "sha256", "group_id"]] = row[["path", "sha256", "group_id"]].tolist()
        write_table(table, project / FLOODABLE_CSV)
        with pytest.raises(DataError, match="not allowed normal"):
            read_gan_photos(project, attempt=2)


# --- Picking --------------------------------------------------------------------------


@pytest.fixture
def picking(project, monkeypatch):  # noqa: F811
    """Pages of 5 with 12 photos: 5, 5 and 2. Picking stops at 8, and 5 are needed."""
    monkeypatch.setattr(floodable, "PER_PAGE", 5)
    monkeypatch.setattr(floodable, "WANTED", 8)
    (project / FLOODABLE_CSV).unlink()
    return project


def picker_for(root: Path) -> Picker:
    return Picker(root, read_gan_photos(root)[1], needed=5)


def test_real_pages_are_fixed_and_do_not_start_with_the_old_parents():
    split, normals, _ = read_gan_photos(PROJECT)
    picker = Picker(PROJECT, normals, 318)
    assert picker.order == Picker(PROJECT, normals, 318).order
    assert sorted(picker.order) == sorted(normals["path"])
    train_normals = split[(split["split"] == "train") & (split["class"] == "normal")]
    assert set(picker.order) <= set(train_normals["path"])
    assert (picker.pages, len(picker.paths(0)), len(picker.paths(58))) == (59, 40, 40)
    old = set(choose_parents(normals, 318)["path"])
    assert len(set(picker.order[:320]) & old) < 100  # about 43 by chance, not 318


def test_picking_continues_goes_back_and_stops_at_enough(picking):
    picker = picker_for(picking)
    picker.save(0, picker.paths(0)[:4], finished=True)
    assert picker.next_page(0) == 1
    picker.save(1, picker.paths(1)[:1], finished=False)  # half done, then the person goes back
    assert (picker.viewed, len(picker.picked)) == (5, 4)

    picker = picker_for(picking)  # started again
    assert picker.first_page() == 1 and picker.picks[1] == picker.paths(1)[:1]
    picker.save(0, picker.paths(0)[:3], finished=True)  # changed their mind on page 1
    picker.save(1, picker.paths(1), finished=True)
    assert picker.complete and len(picker.picked) == 8 and picker.viewed == 10
    assert picker.next_page(1) == 1  # page 3 stays closed
    assert "8 floodable of 10 viewed" in save_list(picker, None, force=False)
    table = read_table(picking / FLOODABLE_CSV, "floodable")
    assert table.columns.tolist() == ["path", "sha256", "group_id", "viewed"]
    assert set(table["path"]) == set(picker.picked) and set(table["viewed"]) == {"10"}


def test_fewer_are_only_enough_after_seeing_all(picking):
    picker = picker_for(picking)
    picker.save(0, picker.paths(0), finished=True)
    picker.save(1, picker.paths(1)[:1], finished=True)
    with pytest.raises(DataError, match="Go on until 8"):  # 6 qualify, but page 3 is not seen
        picker.table()
    picker.save(2, [], finished=True)
    assert len(picker.table()) == 6
    picker.save(0, [], finished=True)
    with pytest.raises(DataError, match="1 photos qualify"):
        picker.table()


def test_foreign_ticks_and_foreign_progress_are_refused(picking):
    picker = picker_for(picking)
    with pytest.raises(DataError, match="do not belong"):
        picker.save(0, picker.paths(1)[:1], finished=True)
    with pytest.raises(DataError, match="do not belong"):
        picker.save(1, [], finished=True)
    picker.save(0, [], finished=True)
    saved = read_json(picking / PROGRESS_JSON)
    write_json({**saved, "order": saved["order"][::-1]}, picking / PROGRESS_JSON)
    with pytest.raises(DataError, match="another list"):
        picker_for(picking)


def test_a_list_is_protected(project):  # noqa: F811
    out = project / "gan"
    with pytest.raises(DataError, match="--force"):
        check_may_write(project, out, force=False)
    check_may_write(project, out, force=True)
    attempt_folder(out, 2).mkdir(parents=True)
    (attempt_folder(out, 2) / CONFIG_FILE).write_text("{}")
    with pytest.raises(DataError, match="final"):
        check_may_write(project, out, force=True)
    (project / SUMMARY_MD).parent.mkdir()
    (project / SUMMARY_MD).write_text("## Attempt 2, x")
    with pytest.raises(DataError, match="final"):
        check_may_write(project, None, force=True)


def test_page_starts_only_on_this_computer(picking, monkeypatch):
    gradio = pytest.importorskip("gradio")
    seen = {}

    def launch(self, **options):
        seen.update(options, analytics=self.analytics_enabled)

    monkeypatch.setattr(gradio.Blocks, "launch", launch)
    monkeypatch.setenv("GRADIO_TEMP_DIR", "unused")
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "unused")
    floodable.start(picking, None, force=False)
    assert (seen["server_name"], seen["share"], seen["analytics"]) == ("127.0.0.1", False, False)


# --- Review and reason ----------------------------------------------------------------


@pytest.mark.parametrize(
    "reason",
    ["", "  ", "good", "PUT YOUR OWN SENTENCE HERE", "TODO write why I chose this", "a b c d e",
     "good good good good", "... --- 1 2 3 4", "What you saw in the grids"],
)  # fmt: skip
def test_placeholder_reasons_are_refused(reason):
    with pytest.raises(DataError, match="your own reason"):
        check_reason(reason)


def test_a_real_reason_is_accepted():
    check_reason("Step 25000: water follows the streets, and houses stay sharp.")


def test_attempt_2_asks_the_clearer_question(generated, capsys):  # noqa: F811
    out = generated / "gan"
    make_sheets(generated, out, 1)
    assert "no believable flood water" in capsys.readouterr().out
    save_review(out, 1, [1, 2, 3])
    tiny_train(generated, 2)
    choose(out, 2, 4, GOOD_REASON)
    generate(generated, out, 2, 4)
    make_sheets(generated, out, 2)
    text = capsys.readouterr().out
    assert "covered by water?" in text and "already in the original does not count" in text
    save_review(out, 2, [1, 2])
    report(generated, out)
    text = (generated / SUMMARY_MD).read_text(encoding="utf-8")
    assert "covered by water?" in text and "cannot tell which one" in text
    shutil.rmtree(attempt_folder(out, 1))
    with pytest.raises(DataError, match="beside attempt2"):
        report(generated, out)


def test_smoke_run_of_attempt_2_uses_the_list(project, capsys):  # noqa: F811
    settings = {name: TINY[name] for name in ("crop", "blocks", "width", "grid_photos")}
    folder = smoke_test(project, project / "gan", 2, settings)
    assert folder == project / "gan_smoke" / "attempt2" and (folder / DONE_FILE).is_file()
    assert f"sees {FLOODABLE} normal and 50 flood" in capsys.readouterr().out


# --- Kaggle ---------------------------------------------------------------------------


def test_hours_stop_after_a_save_and_the_result_stays_the_same(project, tmp_path):  # noqa: F811
    other = Path(shutil.copytree(project, tmp_path / "other"))
    whole = tiny_train(project)
    options = {"settings": TINY, "workers": 0, "hours": 1e-9}
    for step in (2, 4, 6):
        folder = train(other, other / "gan", 1, **options)
        state = torch.load(folder / CHECKPOINT_FILE, weights_only=True)
        assert state["step"] == step
        assert (folder / DONE_FILE).is_file() == (step == 6)
    expected = torch.load(whole / CHECKPOINT_FILE, weights_only=True)
    for name, weight in expected["to_flood"].items():
        assert torch.equal(weight, state["to_flood"][name])


@pytest.mark.parametrize("place", ["my-review", "datasets/someone/my-review/attempt1"])
@pytest.mark.parametrize("zipped", [True, False])
def test_kaggle_session_continues_from_the_furthest_copy(
    project,  # noqa: F811
    tmp_path,
    capsys,
    place,
    zipped,
):
    source, first, second = tmp_path / "input", tmp_path / "one" / "gan", tmp_path / "two" / "gan"
    with pytest.raises(DataError, match="Add Input"):
        kaggle.start(source, first)
    review = failed_review(source / place)
    kaggle.start(source, first)
    assert "It rejected 51 of 100" in capsys.readouterr().out
    assert (first / "attempt1" / REVIEW_FILE).read_bytes() == review.read_bytes()

    options = {"settings": TINY, "workers": 0}
    for name, stop in (("early", 2), ("late", 4)):
        train(project, first, 2, stop_at=stop, **options)
        failed_review(first / "attempt2").write_text(json.dumps({"passed": True}))  # not ours
        packed = kaggle.pack(first)
        (source / name).mkdir()
        if zipped:
            shutil.copy(packed, source / name)
        else:
            zipfile.ZipFile(packed).extractall(source / name)
    names = zipfile.ZipFile(packed).namelist()
    assert f"attempt2/{CHECKPOINT_FILE}" in names
    assert all(name.startswith("attempt2/") for name in names)
    assert "NOT finished" in capsys.readouterr().out

    kaggle.start(source, second)
    assert "with 2 saves" in capsys.readouterr().out
    folder = train(project, second, 2, **options)
    assert (folder / DONE_FILE).is_file()
    kaggle.start(source, second)  # what is already here is never replaced
    assert (folder / DONE_FILE).is_file()


def test_different_reviews_are_refused(tmp_path):
    failed_review(tmp_path / "a")
    failed_review(tmp_path / "b").write_text('{"passed": true}')
    with pytest.raises(DataError, match="Different reviews"):
        kaggle.find_first_review(tmp_path)
