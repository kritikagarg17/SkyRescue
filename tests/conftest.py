"""Dummy images for the tests. No dataset image and no internet is used."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from skyrescue.data.common import CLASSES, RAW_DIR
from skyrescue.data.inspect import inspect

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
