"""Dummy images for the tests. No dataset image and no internet is used."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from skyrescue.data.common import CLASSES, RAW_DIR, SPLIT_CSV, file_hash, write_table
from skyrescue.data.inspect import inspect
from skyrescue.demo.calibrate import calibrate
from skyrescue.demo.predictor import MODEL_DIR, load_predictor
from skyrescue.train.model import build_model
from skyrescue.train.run import CHECKPOINT_FILE, CONFIG_FILE, SETTINGS, make_config, write_json

# Two per fold. With much fewer, one image alone is worth more than the 3 points verify allows.
IMAGES_PER_CLASS = 40


def dummy_image(seed: int) -> Image.Image:
    """Smooth random blobs: different per seed, and still recognisable after resizing."""
    blobs = np.random.default_rng(seed).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    return Image.fromarray(blobs).resize((96, 96), Image.Resampling.BICUBIC)


def save(image: Image.Image, path: Path) -> Path:
    """PNG keeps the pixels exact, so the tests do not depend on JPEG noise."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """An empty dataset folder inside a temporary project."""
    folder = tmp_path / RAW_DIR
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def full_project(raw_dir: Path, tmp_path: Path) -> Path:
    """A project with all five classes and some known copies, already inspected."""
    for class_index, class_name in enumerate(CLASSES):
        for number in range(IMAGES_PER_CLASS):
            image = dummy_image(1000 * class_index + number)
            save(image, raw_dir / class_name / f"{number:03d}.png")
    # A near-duplicate pair inside one class, and one across two classes.
    save(dummy_image(0).resize((60, 60)), raw_dir / "collapsed_building" / "resized.png")
    save(dummy_image(1000).resize((60, 60)), raw_dir / "flood" / "fire_copy.png")
    inspect(tmp_path)
    return tmp_path


# --- A project for the demo -----------------------------------------------------------

DEMO_IMAGES = {"train": 2, "val": 10, "test": 1}


@pytest.fixture(scope="session")
def demo_template(tmp_path_factory) -> Path:
    """Dummy photos, an untrained model and its config, already calibrated.

    The model knows nothing, so no number that comes out of it means anything.
    """
    root = tmp_path_factory.mktemp("demo")
    rows = []
    for class_index, class_name in enumerate(CLASSES):
        for split, count in DEMO_IMAGES.items():
            for number in range(count):
                path = f"{RAW_DIR.as_posix()}/{class_name}/{split}_{number}.png"
                save(dummy_image(1000 * class_index + 100 * len(split) + number), root / path)
                rows.append(
                    {
                        "path": path,
                        "class": class_name,
                        "split": split,
                        "sha256": file_hash(root / path, "sha256"),
                        "group_id": f"g{len(rows)}",
                        "is_synthetic": "false",
                    }
                )
    write_table(pd.DataFrame(rows), root / SPLIT_CSV)
    torch.manual_seed(0)
    folder = root / MODEL_DIR
    folder.mkdir(parents=True)
    torch.save(build_model(weights=None).state_dict(), folder / CHECKPOINT_FILE)
    split_sha256 = file_hash(root / SPLIT_CSV, "sha256")
    write_json(make_config("B", 42, split_sha256, SETTINGS, True, False), folder / CONFIG_FILE)
    calibrate(root)
    return root


@pytest.fixture
def demo_project(demo_template: Path, tmp_path: Path) -> Path:
    """A private copy, so a test may damage it."""
    return Path(shutil.copytree(demo_template, tmp_path / "project"))


@pytest.fixture
def predictor(demo_template: Path):
    return load_predictor(demo_template)
