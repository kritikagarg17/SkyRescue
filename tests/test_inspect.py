from collections import Counter

import numpy as np
import pandas as pd
import pytest
from conftest import dummy_image, save
from PIL import Image, ImageOps

from skyrescue.data.common import (
    CLASSES,
    INVENTORY_CSV,
    INVENTORY_REPORT,
    PAIRS_CSV,
    PREVIEW_PNG,
    DataError,
    read_table,
)
from skyrescue.data.inspect import (
    MAX_DISTANCE,
    find_pairs,
    inspect,
    load_image,
    matching_classes,
    pick_preview_pairs,
)


def read_pairs(root):
    return read_table(root / PAIRS_CSV, "inspect")


@pytest.mark.parametrize(
    ("folder", "expected"),
    [
        ("Collapsed_Building", ["collapsed_building"]),
        ("FLOODED areas", ["flood"]),
        ("traffic_incident", ["traffic"]),
        ("building_fire", ["collapsed_building", "fire"]),
        ("misc", []),
    ],
)
def test_folder_keywords(folder, expected):
    assert matching_classes(folder) == expected


@pytest.mark.parametrize("folder", ["misc", "building_fire"])
def test_unclear_folder_stops_and_is_listed(raw_dir, tmp_path, folder):
    save(dummy_image(1), raw_dir / "fire" / "a.png")
    save(dummy_image(2), raw_dir / folder / "b.png")
    with pytest.raises(DataError, match=folder):
        inspect(tmp_path)
    assert not (tmp_path / INVENTORY_CSV).exists()


def test_broken_images_are_logged_and_skipped(raw_dir, tmp_path):
    good = save(dummy_image(1), raw_dir / "fire" / "good.png")
    (raw_dir / "fire" / "not_an_image.jpg").write_text("hello")
    # The header is intact here, so only a full decode notices the problem.
    (raw_dir / "fire" / "cut_off.png").write_bytes(good.read_bytes()[:2000])
    inspect(tmp_path)
    inventory = read_table(tmp_path / INVENTORY_CSV, "inspect")
    assert inventory["path"].tolist() == ["data/raw/aider/fire/good.png"]
    report = (tmp_path / INVENTORY_REPORT).read_text(encoding="utf-8")
    assert "not_an_image.jpg" in report and "cut_off.png" in report
    assert str(tmp_path) not in report


def test_mac_junk_is_ignored(raw_dir, tmp_path):
    save(dummy_image(1), raw_dir / "fire" / "a.png")
    (raw_dir / "fire" / "._a.png").write_text("junk")
    (raw_dir / "__MACOSX").mkdir()
    (raw_dir / "__MACOSX" / "b.png").write_text("junk")
    inspect(tmp_path)
    assert len(read_table(tmp_path / INVENTORY_CSV, "inspect")) == 1


def test_exif_rotation_is_applied(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 degrees to view"
    dummy_image(1).resize((80, 40)).save(tmp_path / "sideways.jpg", exif=exif)
    assert load_image(tmp_path / "sideways.jpg").size == (40, 80)


def test_exact_duplicate_is_found(raw_dir, tmp_path):
    save(dummy_image(1), raw_dir / "fire" / "a.png")
    save(dummy_image(1), raw_dir / "fire" / "b.png")
    inspect(tmp_path)
    pair = read_pairs(tmp_path).iloc[0]
    assert (pair["distance"], pair["same_file"]) == ("0", "True")


def test_resized_copy_is_found(raw_dir, tmp_path):
    save(dummy_image(1), raw_dir / "fire" / "a.png")
    save(dummy_image(1).resize((50, 50)), raw_dir / "fire" / "b.png")
    save(dummy_image(2), raw_dir / "fire" / "unrelated.png")
    inspect(tmp_path)
    pairs = read_pairs(tmp_path)
    assert len(pairs) == 1
    assert int(pairs.iloc[0]["distance"]) <= 4
    assert pairs.iloc[0]["same_file"] == "False"


def test_mirrored_copy_is_found(raw_dir, tmp_path):
    save(dummy_image(1), raw_dir / "fire" / "a.png")
    save(ImageOps.mirror(dummy_image(1)), raw_dir / "fire" / "b.png")
    inspect(tmp_path)
    pair = read_pairs(tmp_path).iloc[0]
    assert (pair["distance"], pair["mirrored"]) == ("0", "True")


def test_chunks_give_the_same_pairs_as_a_simple_loop():
    # Few random bits, so that many pairs fall on both sides of the limit.
    values = np.random.default_rng(0).integers(0, 2**24, (40, 2))
    inventory = pd.DataFrame(
        {
            "path": [f"{i}.png" for i in range(40)],
            "class": "fire",
            "sha256": [str(i) for i in range(40)],
            "phash": [f"{a:016x}" for a, _ in values.tolist()],
            "phash_flipped": [f"{b:016x}" for _, b in values.tolist()],
        }
    )
    expected = {}
    for i, (normal, _) in enumerate(values.tolist()):
        for j in range(i + 1, 40):
            other, other_flipped = values.tolist()[j]
            distance = min((normal ^ other).bit_count(), (normal ^ other_flipped).bit_count())
            if distance <= MAX_DISTANCE:
                expected[f"{i}.png", f"{j}.png"] = distance
    pairs = find_pairs(inventory, chunk_rows=7)
    found = {(pair.path_a, pair.path_b): pair.distance for pair in pairs.itertuples()}
    assert found == expected
    assert 0 < len(expected) < 40 * 39 / 2


def make_pairs(rows):
    """Build a pairs table from (class_a, class_b, distance, same_file, how many)."""
    columns = ["class_a", "class_b", "distance", "same_file"]
    table = pd.DataFrame([row[:4] for row in rows for _ in range(row[4])], columns=columns)
    return table.assign(path_a=[f"{i}.png" for i in range(len(table))])


def test_preview_is_spread_over_classes_and_repeatable():
    rows = [("normal", "normal", 4, False, 500)]
    rows += [(name, name, 4, False, 5) for name in CLASSES if name != "normal"]
    pairs = make_pairs(rows)
    chosen = pick_preview_pairs(pairs)
    assert Counter(chosen["class_a"]) == dict.fromkeys(CLASSES, 2)
    pd.testing.assert_frame_equal(chosen, pick_preview_pairs(pairs))


def test_preview_fills_up_when_small_classes_run_out():
    pairs = make_pairs([("normal", "normal", 4, False, 50), ("fire", "flood", 4, False, 1)])
    chosen = pick_preview_pairs(pairs)
    assert len(chosen) == 10
    assert (chosen["class_a"] == "fire").sum() == 1


def test_preview_shows_identical_files_last():
    pairs = make_pairs([("fire", "fire", 0, True, 50), ("normal", "normal", 0, False, 4)])
    chosen = pick_preview_pairs(pairs)
    assert chosen["same_file"].tolist() == [False] * 4 + [True] * 6


def test_preview_picture_is_written(full_project):
    with Image.open(full_project / PREVIEW_PNG) as preview:
        assert preview.width > 1000
