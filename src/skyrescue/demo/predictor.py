"""The one predictor used by calibration, robustness, golden set, photo mode and video mode.

Because they all share it, the numbers in the reports describe exactly what the demo does.
"""

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import v2

from skyrescue.data.common import CLASSES, SPLIT_CSV, DataError, file_hash
from skyrescue.demo.quality import LIMIT_NAMES, is_noisy, measure_quality, quality_warnings
from skyrescue.demo.rules import decide, to_probabilities
from skyrescue.train.dataset import CROP, to_model_input
from skyrescue.train.model import build_model
from skyrescue.train.prepare import SHORTER_SIDE, shrink
from skyrescue.train.run import CHECKPOINT_FILE, CONFIG_FILE, read_json

# Arms A and B tied on macro-F1. B varied less between seeds, and seed 42 was its best on
# validation. That is the whole reason: B was not shown to be better than A.
ARM = "B"
MODEL_SEED = 42
MODEL_DIR = Path("models/B_seed42")
SETTINGS_JSON = Path("configs/demo_b_seed42.json")

VIEWS = ["center", "whole"]
MAX_RATIO = 2  # a photo longer than 2:1 loses its ends
SETTINGS_KEYS = {
    "model_sha256", "split_sha256", "classes", "view", "temperature", "t_alert", "t_normal",
    "quality_limits",
}  # fmt: skip

Box = tuple[int, int, int, int]  # left, top, right, bottom in pixels


# --- 1. Load the model ----------------------------------------------------------------


def check_model_config(config: dict, root: Path) -> None:
    """Stop if this is not the model the demo was planned for.

    A model with another class order would load without any error and then call
    a flood a fire.
    """
    expected = {
        "arm": ARM,
        "seed": MODEL_SEED,
        "classes": CLASSES,
        "split_sha256": file_hash(root / SPLIT_CSV, "sha256"),
        "smoke": False,
    }
    wrong = [
        f"{key} is {config.get(key)!r}, expected {value!r}"
        for key, value in expected.items()
        if config.get(key) != value
    ]
    if wrong:
        raise DataError(
            f"{(MODEL_DIR / CONFIG_FILE).as_posix()} does not fit this demo:\n  "
            + "\n  ".join(wrong)
        )


def load_model(root: Path) -> nn.Module:
    """Load the trained weights, after checking that they are the right ones."""
    folder = root / MODEL_DIR
    missing = [name for name in (CHECKPOINT_FILE, CONFIG_FILE) if not (folder / name).is_file()]
    if missing:
        raise DataError(
            f"Missing in {folder}: {', '.join(missing)}. Copy {CHECKPOINT_FILE} and {CONFIG_FILE} "
            f"of the run {ARM}_seed{MODEL_SEED} from Google Drive into this folder."
        )
    if not (root / SPLIT_CSV).is_file():
        raise DataError(f"{root / SPLIT_CSV} not found. Run the command from the project folder.")
    try:
        config = read_json(folder / CONFIG_FILE)
    except ValueError as error:
        raise DataError(f"{folder / CONFIG_FILE} is damaged. Copy it again.") from error
    check_model_config(config, root)

    model = build_model(weights=None)  # our own weights follow, so nothing is downloaded
    try:
        # weights_only refuses anything but numbers: a normal .pt file could run hidden code.
        weights = torch.load(folder / CHECKPOINT_FILE, map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
    except (OSError, RuntimeError, EOFError, TypeError, pickle.UnpicklingError) as error:
        raise DataError(
            f"{folder / CHECKPOINT_FILE} is damaged or not a ResNet-18 with five classes. "
            "Copy it again."
        ) from error
    return model.eval()


# --- 2. What the model sees -----------------------------------------------------------


def cut_area(size: tuple[int, int]) -> Box:
    """Return the middle part of a photo that is not longer than 2:1. Most photos stay whole."""
    width, height = size
    new_width = min(width, MAX_RATIO * height)
    new_height = min(height, MAX_RATIO * width)
    left, top = (width - new_width) // 2, (height - new_height) // 2
    return left, top, left + new_width, top + new_height


def make_small(photo: Image.Image) -> Image.Image:
    """Cut to 2:1 if needed and shrink the shorter side to 256, as "prepare" did for training."""
    area = cut_area(photo.size)
    if area != (0, 0, *photo.size):
        photo = photo.crop(area)
    return shrink(photo)


def view_area(small_size: tuple[int, int], view: str) -> Box:
    """Return the part of the small photo that goes into the model.

    "center" is the 224 pixel square used in training. "whole" keeps everything.
    ResNet-18 accepts other sizes, because its last step before the classifier
    averages over all positions.
    """
    width, height = small_size
    if view == "whole":
        return 0, 0, width, height
    left, top = round((width - CROP) / 2), round((height - CROP) / 2)
    return left, top, left + CROP, top + CROP


def seen_area(photo_size: tuple[int, int], view: str) -> Box:
    """Return the same part in pixels of the original photo, to draw it there."""
    left, top, right, bottom = cut_area(photo_size)
    scale = min(right - left, bottom - top) / SHORTER_SIDE
    small_size = (round((right - left) / scale), round((bottom - top) / scale))
    area = view_area(small_size, view)
    return (
        left + round(area[0] * scale),
        top + round(area[1] * scale),
        min(left + round(area[2] * scale), right),
        min(top + round(area[3] * scale), bottom),
    )


def to_tensor(small: Image.Image, view: str) -> torch.Tensor:
    """Make a batch with one image, scaled the same way as in training."""
    transform = v2.Compose([v2.ToImage(), *to_model_input()])
    return transform(small.crop(view_area(small.size, view))).unsqueeze(0)


@torch.no_grad()
def compute_logits(model: nn.Module, small: Image.Image, view: str) -> np.ndarray:
    """Return the five raw scores."""
    return model(to_tensor(small, view))[0].double().numpy()


# --- 3. The settings from calibrate ---------------------------------------------------


def load_settings(root: Path) -> dict:
    """Read the settings and stop if they are missing, incomplete or for another split."""
    path = root / SETTINGS_JSON
    if not path.is_file():
        raise DataError(f"{path} not found. Run 'python -m skyrescue.demo.calibrate' first.")
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise DataError(f"{path} is damaged. Run calibrate again.") from error
    if "noise" not in settings.get("quality_limits", {}):
        raise DataError(
            f"{path} was made before the noise check existed and has no noise limit. "
            "Run 'python -m skyrescue.demo.calibrate' again."
        )
    complete = (
        set(settings) >= SETTINGS_KEYS
        and settings["classes"] == CLASSES
        and settings["view"] in VIEWS
        and set(settings["quality_limits"]) == LIMIT_NAMES
        and settings["split_sha256"] == file_hash(root / SPLIT_CSV, "sha256")
    )
    if not complete:
        raise DataError(f"{path} does not fit this code and split. Run calibrate again.")
    return settings


# --- 4. The predictor -----------------------------------------------------------------


@dataclass
class Prediction:
    """Everything the demo shows about one photo or video frame."""

    status: str
    probabilities: np.ndarray
    warnings: list[str]
    noisy: bool  # above the noise limit, so never called NORMAL
    small: Image.Image  # exactly what was judged, kept for the heatmap

    @property
    def ranking(self) -> list[int]:
        """Class numbers from most to least likely."""
        return np.argsort(-self.probabilities, kind="stable").tolist()

    @property
    def class_name(self) -> str:
        return CLASSES[self.ranking[0]]

    @property
    def confidence(self) -> float:
        return float(self.probabilities.max())


class Predictor:
    """The model together with its settings."""

    def __init__(self, model: nn.Module, settings: dict, warning: str = ""):
        self.model = model
        self.settings = settings
        self.warning = warning

    def predict(self, photo: Image.Image) -> Prediction:
        """Judge an RGB photo of any size."""
        return self.predict_small(make_small(photo))

    def predict_small(self, small: Image.Image) -> Prediction:
        """Judge a photo that is already small. Robustness damages the small photo first."""
        logits = compute_logits(self.model, small, self.settings["view"])
        probabilities = to_probabilities(logits[None], self.settings["temperature"])
        limits = self.settings["quality_limits"]
        measured = measure_quality(small)
        noisy = is_noisy(measured, limits)
        status = decide(
            probabilities, self.settings["t_alert"], self.settings["t_normal"], np.array([noisy])
        )[0]
        return Prediction(
            status, probabilities[0], quality_warnings(measured, limits), noisy, small
        )


def load_predictor(root: Path) -> Predictor:
    """Load model and settings, and warn if they were not made for each other."""
    model = load_model(root)
    settings = load_settings(root)
    warning = ""
    if file_hash(root / MODEL_DIR / CHECKPOINT_FILE, "sha256") != settings["model_sha256"]:
        warning = (
            "The model file is not the one that was calibrated, so confidence and status "
            "may be wrong. Run 'python -m skyrescue.demo.calibrate' again."
        )
        print(f"WARNING: {warning}")
    return Predictor(model, settings, warning)
