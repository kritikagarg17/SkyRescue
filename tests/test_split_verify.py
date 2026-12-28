import pandas as pd
import pytest

from skyrescue.data import verify as verify_module
from skyrescue.data.common import (
    CLASSES,
    GOLDEN_CSV,
    INVENTORY_CSV,
    PAIRS_CSV,
    SPLIT_CSV,
    SPLIT_REPORT,
    DataError,
    read_table,
    write_table,
)
from skyrescue.data.split import assign_groups, main, remove_exact_duplicates, split_dataset
from skyrescue.data.verify import find_problems, verify


def write_fake_inspect_results(root, groups_per_class=100, group_size=1):
    """Write the two CSV files that split reads, so big cases need no real images."""
    rows, pairs = [], []
    for class_name in CLASSES:
        for group in range(groups_per_class):
            names = [f"{class_name}/{group:03d}_{copy}.png" for copy in range(group_size)]
            rows += [
                {"path": name, "class": class_name, "source": "dummy", "sha256": f"sha-{name}"}
                for name in names
            ]
            # Link neighbours only, so a group is a chain like frames of a video.
            pairs += [
                [a, b, class_name, class_name, 2] for a, b in zip(names, names[1:], strict=False)
            ]
    columns = ["path_a", "path_b", "class_a", "class_b", "distance"]
    write_table(pd.DataFrame(rows), root / INVENTORY_CSV)
    write_table(pd.DataFrame(pairs, columns=columns), root / PAIRS_CSV)


def load_results(root):
    return read_table(root / SPLIT_CSV, "split"), read_table(root / GOLDEN_CSV, "split")


@pytest.fixture
def good_split(tmp_path):
    write_fake_inspect_results(tmp_path)
    split_dataset(tmp_path, threshold=4)
    return tmp_path


def test_duplicates_in_one_class_keep_one():
    inventory = pd.DataFrame(
        {"path": ["a", "b", "c"], "class": ["fire"] * 3, "sha256": ["1", "1", "2"]}
    )
    kept, removed = remove_exact_duplicates(inventory)
    assert kept["path"].tolist() == ["a", "c"]
    assert removed == [["b", "fire", "copy of a"]]


def test_duplicates_in_different_classes_are_all_removed():
    inventory = pd.DataFrame(
        {"path": ["a", "b", "c"], "class": ["fire", "flood", "fire"], "sha256": ["1", "1", "2"]}
    )
    kept, removed = remove_exact_duplicates(inventory)
    assert kept["path"].tolist() == ["c"]
    assert [row[0] for row in removed] == ["a", "b"]


def test_chain_of_near_duplicates_is_one_group():
    pairs = pd.DataFrame({"path_a": ["a", "b"], "path_b": ["b", "c"]})
    a, b, c, d = assign_groups(["a", "b", "c", "d"], pairs)
    assert a == b == c != d


def test_real_images_from_inspect_to_verify(full_project):
    split_dataset(full_project, threshold=4)
    verify(full_project)
    split, _ = load_results(full_project)
    rows = split.set_index(split["path"].str.removeprefix("data/raw/aider/"))

    original, resized = "collapsed_building/000.png", "collapsed_building/resized.png"
    assert rows.loc[original, "group_id"] == rows.loc[resized, "group_id"]

    # The class conflict is kept, stays together, and is listed for a person.
    fire, flood = "fire/000.png", "flood/fire_copy.png"
    assert rows.loc[fire, "group_id"] == rows.loc[flood, "group_id"]
    assert rows.loc[fire, "split"] == rows.loc[flood, "split"]
    report = (full_project / SPLIT_REPORT).read_text(encoding="utf-8")
    assert "fire_copy.png" in report.split("## Class conflicts")[1].split("##")[0]


def test_groups_never_cross_splits(tmp_path):
    write_fake_inspect_results(tmp_path, groups_per_class=60, group_size=4)
    split_dataset(tmp_path, threshold=4)
    split, _ = load_results(tmp_path)
    assert split["group_id"].nunique() == 60 * len(CLASSES)
    assert (split.groupby("group_id")["split"].nunique() == 1).all()


def test_split_file_and_golden_candidates(good_split):
    split, golden = load_results(good_split)
    assert list(split.columns) == [
        "path", "class", "source", "split", "sha256", "group_id", "is_synthetic", "parent_image",
    ]  # fmt: skip
    assert set(split["is_synthetic"]) == {"false"}
    assert set(split["parent_image"]) == {""}
    assert set(golden["split"]) == {"val"}
    assert golden["class"].value_counts().to_dict() == dict.fromkeys(CLASSES, 10)
    assert golden["group_id"].is_unique
    assert set(golden["checked"]) == {""}


def test_same_seed_gives_same_split(good_split):
    before = [(good_split / path).read_bytes() for path in (SPLIT_CSV, GOLDEN_CSV)]
    split_dataset(good_split, threshold=4, force=True)
    assert before == [(good_split / path).read_bytes() for path in (SPLIT_CSV, GOLDEN_CSV)]


def test_refuses_to_overwrite_without_force(good_split):
    (good_split / SPLIT_CSV).write_text("my split")
    with pytest.raises(DataError, match="--force"):
        split_dataset(good_split, threshold=4)
    assert (good_split / SPLIT_CSV).read_text() == "my split"


def test_too_few_groups_stops_even_with_many_images(tmp_path):
    write_fake_inspect_results(tmp_path, groups_per_class=19, group_size=10)
    with pytest.raises(DataError, match="at least 20 near-duplicate groups.*fire: 19"):
        split_dataset(tmp_path, threshold=4)
    assert not (tmp_path / SPLIT_CSV).exists()
    # At threshold 0 the same images are all separate groups, so the split works.
    split_dataset(tmp_path, threshold=0)


def test_large_group_gives_warning(tmp_path, capsys):
    write_fake_inspect_results(tmp_path, groups_per_class=20, group_size=51)
    split_dataset(tmp_path, threshold=4)
    assert "more than 50 images" in capsys.readouterr().out


def test_threshold_is_required_and_limited(tmp_path):
    with pytest.raises(SystemExit):
        main(["--root", str(tmp_path)])
    assert main(["--root", str(tmp_path), "--threshold", "13"]) == 1


def test_verify_fails_on_a_leaked_split(good_split):
    split, _ = load_results(good_split)
    train_row = split.index[split["split"] == "train"][0]
    test_row = split.index[split["split"] == "test"][0]
    split.loc[test_row, ["group_id", "sha256"]] = split.loc[train_row, ["group_id", "sha256"]]
    write_table(split, good_split / SPLIT_CSV)
    with pytest.raises(DataError, match="group_id .* more than one split") as error:
        verify(good_split)
    assert "sha256" in str(error.value)
    assert verify_module.main(["--root", str(good_split)]) == 1


def test_verify_finds_the_other_problems(good_split):
    split, golden = load_results(good_split)
    assert find_problems(split, golden) == []

    no_fire_test = split[(split["class"] != "fire") | (split["split"] != "test")]
    assert "fire is missing from test" in find_problems(no_fire_test, golden)

    is_flood_val = (split["class"] == "flood") & (split["split"] == "val")
    fewer_val = split.drop(split.index[is_flood_val][:5])
    assert any(p.startswith("flood: val has") for p in find_problems(fewer_val, golden.head(0)))

    synthetic = split.copy()
    synthetic.loc[0, "is_synthetic"] = "true"
    assert any("synthetic" in p for p in find_problems(synthetic, golden))

    from_test = golden.copy()
    from_test.loc[0, "path"] = split.loc[split["split"] == "test", "path"].iloc[0]
    assert any("not from validation" in p for p in find_problems(split, from_test))
