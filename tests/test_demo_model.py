"""Tests for the predictor, Grad-CAM, reports and golden set. Dummy photos, untrained model."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import dummy_image, save
from PIL import Image

from skyrescue.data.common import CLASSES, GOLDEN_CSV, SPLIT_CSV, DataError, write_table
from skyrescue.data.inspect import load_image
from skyrescue.demo import golden
from skyrescue.demo.app import analyse_photo
from skyrescue.demo.calibrate import REPORT, collect_outputs
from skyrescue.demo.calibrate import main as calibrate_main
from skyrescue.demo.gradcam import CELL, compute_heatmap, draw_heatmap, stretch_cells
from skyrescue.demo.predictor import (
    MODEL_DIR,
    SETTINGS_JSON,
    load_model,
    load_predictor,
    load_settings,
    make_small,
    seen_area,
    to_tensor,
)
from skyrescue.demo.quality import NOISE_MESSAGE
from skyrescue.demo.robustness import REPORT as ROBUSTNESS_REPORT
from skyrescue.demo.robustness import damage
from skyrescue.demo.robustness import main as robustness_main
from skyrescue.demo.rules import ALERT, NOT_SURE, to_probabilities
from skyrescue.train.dataset import plain_transform, select_split
from skyrescue.train.report import SUMMARY_MD
from skyrescue.train.run import CHECKPOINT_FILE, CONFIG_FILE, read_json, write_json

# --- model checks ---------------------------------------------------------------------


@pytest.mark.parametrize("name", [CHECKPOINT_FILE, CONFIG_FILE])
def test_missing_model_file_is_named(demo_project, name):
    (demo_project / MODEL_DIR / name).unlink()
    with pytest.raises(DataError, match=name):
        load_model(demo_project)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("arm", "A"),
        ("seed", 43),
        ("classes", CLASSES[::-1]),
        ("split_sha256", "0" * 64),
        ("smoke", True),
    ],
)
def test_wrong_model_config_stops(demo_project, key, value):
    path = demo_project / MODEL_DIR / CONFIG_FILE
    write_json(read_json(path) | {key: value}, path)
    with pytest.raises(DataError, match=key):
        load_model(demo_project)


def test_damaged_model_file_stops(demo_project):
    (demo_project / MODEL_DIR / CHECKPOINT_FILE).write_bytes(b"not a model")
    with pytest.raises(DataError, match="damaged"):
        load_model(demo_project)


def test_missing_settings_name_the_command(demo_project):
    (demo_project / SETTINGS_JSON).unlink()
    with pytest.raises(DataError, match="demo.calibrate"):
        load_predictor(demo_project)


def test_settings_from_before_the_noise_check_ask_for_calibrate(demo_project):
    path = demo_project / SETTINGS_JSON
    settings = read_json(path)
    del settings["quality_limits"]["noise"]
    write_json(settings, path)
    with pytest.raises(DataError, match="no noise limit.*demo.calibrate"):
        load_predictor(demo_project)


def test_predictor_never_calls_a_noisy_photo_normal(predictor):
    """The real way through the demo, with a model that is pushed to one answer."""
    photo = dummy_image(4)
    predictor.settings |= {"temperature": 1.0, "t_alert": 0.8, "t_normal": 0.8}
    limits = predictor.settings["quality_limits"]
    bias = predictor.model.fc.bias.data
    for class_name, noisy_status in (("normal", NOT_SURE), ("fire", ALERT)):
        bias[:] = 0
        bias[CLASSES.index(class_name)] = 100
        limits["noise"] = 1000
        calm = predictor.predict(photo)
        assert calm.status == ("NORMAL" if class_name == "normal" else ALERT)
        assert NOISE_MESSAGE not in calm.warnings
        limits["noise"] = -1
        noisy = predictor.predict(photo)
        assert noisy.status == noisy_status and noisy.class_name == class_name
        assert NOISE_MESSAGE in noisy.warnings


def test_another_model_file_gives_a_warning(demo_project):
    assert load_predictor(demo_project).warning == ""
    path = demo_project / MODEL_DIR / CHECKPOINT_FILE
    weights = torch.load(path, weights_only=True)
    weights["fc.bias"] += 1
    torch.save(weights, path)
    assert "calibrated" in load_predictor(demo_project).warning


# --- views ----------------------------------------------------------------------------


def test_center_view_is_exactly_the_training_view():
    small = make_small(dummy_image(1).resize((400, 300)))
    assert torch.equal(to_tensor(small, "center")[0], plain_transform()(small))


def test_whole_view_keeps_a_mark_at_the_edge_that_center_loses():
    photo = Image.new("RGB", (512, 256), "black")
    photo.paste("white", (0, 100, 30, 150))
    small = make_small(photo)
    assert to_tensor(small, "whole").shape[-2:] == (256, 512)
    assert to_tensor(small, "whole").unique().numel() > 3
    assert to_tensor(small, "center").unique().numel() == 3  # only black, once per channel


def test_very_long_photos_are_cut_to_two_to_one():
    assert make_small(Image.new("RGB", (3000, 100))).size == (512, 256)
    assert make_small(Image.new("RGB", (1, 5000))).size == (256, 512)
    assert seen_area((3000, 100), "whole") == (1400, 0, 1600, 100)
    assert seen_area((512, 256), "center") == (144, 16, 368, 240)


@pytest.mark.parametrize("view", ["center", "whole"])
def test_demo_and_evaluation_give_identical_predictions(demo_template, predictor, view):
    """Calibration, photo mode and the predictor must all agree to the last digit."""
    table = pd.read_csv(demo_template / SPLIT_CSV, dtype=str)
    val = select_split(table, "val").head(5)
    predictor.settings["view"] = view
    limits = predictor.settings["quality_limits"]
    logits = collect_outputs(predictor.model, val, demo_template, limits)[0][view]
    measured = to_probabilities(logits, predictor.settings["temperature"])
    for expected, path in zip(measured, val["path"], strict=True):
        file = demo_template / path
        direct = predictor.predict(load_image(file))
        assert np.array_equal(direct.probabilities, expected)
        shown = analyse_photo(predictor, str(file))
        assert list(shown[1].values()) == expected.tolist()
        assert shown[0].startswith(f"# {direct.status}")


# --- Grad-CAM -------------------------------------------------------------------------


@pytest.mark.parametrize("view", ["center", "whole"])
def test_heatmap_has_the_size_of_the_model_input(predictor, view):
    small = make_small(dummy_image(2).resize((400, 300)))
    heatmap = compute_heatmap(predictor.model, small, view, 0)
    assert heatmap.shape == tuple(to_tensor(small, view).shape[-2:])
    assert 0 <= heatmap.min() and heatmap.max() <= 1
    assert not predictor.model.layer4[-1]._forward_hooks


def test_cells_are_drawn_where_the_model_looked(predictor):
    """Compare the drawn position of a cell with the pixels that really influence it."""
    pixels = torch.randn(1, 3, 320, 320, requires_grad=True)
    model = predictor.model
    layers = [model.conv1, model.bn1, model.relu, model.maxpool]
    layers += [model.layer1, model.layer2, model.layer3, model.layer4]
    torch.nn.Sequential(*layers)(pixels)[0, :, 4, 4].sum().backward()
    influence = pixels.grad.abs().sum(dim=(0, 1, 2)).numpy()
    centre = (influence * np.arange(320)).sum() / influence.sum()

    cells = np.zeros((10, 10), dtype=np.float32)
    cells[4, 4] = 1
    drawn = stretch_cells(cells, 320, 320)
    assert np.unravel_index(drawn.argmax(), drawn.shape) == (4 * CELL, 4 * CELL)
    assert abs(centre - 4 * CELL) < CELL / 2


def test_heatmap_is_laid_over_the_area_the_model_saw():
    photo = Image.new("RGB", (600, 200), "black")  # 3:1, so 100 pixels on each side are cut
    changed = np.asarray(draw_heatmap(photo, np.ones((256, 512)), "whole")).any(axis=2)
    assert not changed[:, :100].any() and not changed[:, 500:].any()
    assert changed[:, 100:500].all()
    assert (np.asarray(draw_heatmap(photo, np.ones((256, 512)), "whole"))[0, 100] == 255).all()


def test_heatmap_colours_are_rgb():
    """The strongest place must be red, not blue."""
    heatmap = np.ones((256, 256))
    picture = draw_heatmap(Image.new("RGB", (256, 256), "black"), heatmap, "whole")
    red, _, blue = np.asarray(picture)[128, 128]
    assert red > 50 and blue == 0


# --- calibrate and robustness ---------------------------------------------------------


def test_calibrate_writes_settings_and_report(demo_template):
    settings = load_settings(demo_template)
    assert 0.5 <= settings["t_alert"] <= 0.95 and 0.5 <= settings["t_normal"] <= 0.99
    text = (demo_template / REPORT).read_text(encoding="utf-8")
    for part in (
        "Cross-fitted",
        "best epoch",
        "Missed disasters",
        "plain rule",
        "NOT met",
        "noise limit",
    ):
        assert part in text
    assert "NOT met" in text


def test_calibrate_and_robustness_never_open_test_photos(demo_project):
    """Both still work when the test photos do not exist at all."""
    table = pd.read_csv(demo_project / SPLIT_CSV)
    for path in table.loc[table["split"] == "test", "path"]:
        (demo_project / path).unlink()
    before = json.loads((demo_project / SETTINGS_JSON).read_text())
    assert calibrate_main(["--root", str(demo_project)]) == 0
    assert json.loads((demo_project / SETTINGS_JSON).read_text()) == before  # repeatable
    assert robustness_main(["--root", str(demo_project)]) == 0
    text = (demo_project / ROBUSTNESS_REPORT).read_text(encoding="utf-8")
    for condition in ("clean", "blur", "dark", "haze", "noise"):
        assert f"| {condition} |" in text


def test_damage_is_repeatable_and_does_what_it_says():
    small = make_small(dummy_image(3))
    pixels = np.asarray(small).astype(int)
    assert np.asarray(damage(small, "dark", 1)).mean() < 0.5 * pixels.mean()
    assert np.asarray(damage(small, "haze", 1)).std() < pixels.std()
    noise = np.asarray(damage(small, "noise", 1))
    assert np.array_equal(noise, np.asarray(damage(small, "noise", 1)))
    assert not np.array_equal(noise, np.asarray(damage(small, "noise", 2)))
    sharp = Image.fromarray(np.random.default_rng(0).integers(0, 256, (256, 256, 3), np.uint8))
    assert np.asarray(damage(sharp, "blur", 1)).std() < np.asarray(sharp).std()


# --- golden set -----------------------------------------------------------------------


@pytest.fixture
def golden_project(demo_project):
    """Three candidates and two mistakes, one of them the same photo: four photos."""
    val = select_split(pd.read_csv(demo_project / SPLIT_CSV, dtype=str), "val")
    write_table(val.iloc[:3], demo_project / GOLDEN_CSV)
    lines = [f"| {path} | fire | flood | 0.9 | B_seed42 | 1 of 6 |" for path in val["path"][2:4]]
    text = f"# x\n\n{golden.MISTAKES_TITLE}\n\n| photo |\n" + "\n".join(lines) + "\n\n## Runs\n"
    (demo_project / SUMMARY_MD).write_text(text, encoding="utf-8")
    return demo_project


def run_golden(root, *args):
    return golden.main(["--root", str(root), *args])


def test_golden_sheet_shows_every_photo_once(golden_project):
    assert golden.list_golden(golden_project)["number"].tolist() == [1, 2, 3, 4]
    assert run_golden(golden_project, "sheet") == 0
    assert (golden_project / golden.SHEET_DIR / "golden_sheet_1.png").is_file()


def test_golden_mark(golden_project, capsys):
    split_before = (golden_project / SPLIT_CSV).read_bytes()
    assert run_golden(golden_project, "mark", "--bad", "3", "1", "--unsure", "2") == 0
    saved = pd.read_csv(golden_project / golden.CHECKED_CSV)
    assert saved["judgement"].tolist() == ["bad", "unsure", "bad", "ok"]
    assert (golden_project / SPLIT_CSV).read_bytes() == split_before
    assert run_golden(golden_project, "mark", "--bad", "9") == 1
    assert run_golden(golden_project, "mark", "--bad", "2", "--unsure", "2") == 1
    assert "Unknown numbers" in capsys.readouterr().out


def test_golden_run_lists_changes_and_keeps_the_saved_result(golden_project, capsys):
    assert run_golden(golden_project, "run") == 0
    saved = golden_project / golden.RESULTS_CSV
    assert run_golden(golden_project, "run") == 0
    assert "0 change(s)" in capsys.readouterr().out
    table = pd.read_csv(saved, dtype=str)
    table.loc[1, "status"] = "SOMETHING ELSE"
    write_table(table, saved)
    changed = saved.read_bytes()
    assert run_golden(golden_project, "run") == 0
    output = capsys.readouterr().out
    assert "1 change(s)" in output and "2: SOMETHING ELSE" in output
    assert saved.read_bytes() == changed
    assert run_golden(golden_project, "run", "--save") == 0
    assert saved.read_bytes() != changed


def test_golden_refuses_test_photos(golden_project):
    table = pd.read_csv(golden_project / SPLIT_CSV, dtype=str)
    write_table(table[table["split"] == "test"], golden_project / GOLDEN_CSV)
    with pytest.raises(DataError, match="not in validation"):
        golden.list_golden(golden_project)


def test_the_real_golden_set_has_69_photos():
    """Uses only the lists in the repository, no photo."""
    from pathlib import Path

    assert len(golden.list_golden(Path(__file__).parents[1])) == 69


def test_photo_mode_messages(predictor, tmp_path):
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"no photo")
    text = tmp_path / "notes.txt"
    text.write_text("hello")
    for path, message in ((None, "choose"), (broken, "damaged"), (text, "supported")):
        with pytest.raises(DataError, match=message):
            analyse_photo(predictor, path and str(path))


def test_photo_mode_refuses_large_files(predictor, tmp_path, monkeypatch):
    monkeypatch.setattr("skyrescue.demo.app.MAX_MB", 0)
    with pytest.raises(DataError, match="too large"):
        analyse_photo(predictor, str(save(dummy_image(1), tmp_path / "a.png")))
