"""Feed images to the model: which rows, which transforms, and in which order."""

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import InterpolationMode, v2

from skyrescue.data.common import CLASSES, SPLIT_SHARES, DataError
from skyrescue.data.inspect import load_image
from skyrescue.train.prepare import SHORTER_SIDE, processed_path

CROP = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
# Fills the corners that rotation leaves empty. Black would become a clue seen only in training.
MEAN_COLOUR = [round(255 * value) for value in IMAGENET_MEAN]

# The ONLY difference between arms A and B. The run config stores these numbers too.
TRAIN_TRANSFORMS = {
    "A": {"name": "resize and center crop"},
    "B": {
        "name": "random augmentation",
        "crop_scale": [0.7, 1.0],
        "flip": 0.5,
        "degrees": 10,
        "brightness": 0.2,
        "contrast": 0.2,
        "saturation": 0.2,
    },
}
# Sprint 3: exactly arm B, but with this many flood photos in train instead of all of them.
FEW_FLOOD_ARMS = {"B50": 50, "B20": 20}
TRAIN_TRANSFORMS |= {arm: TRAIN_TRANSFORMS["B"] for arm in FEW_FLOOD_ARMS}


# --- Which rows -----------------------------------------------------------------------


def select_split(table: pd.DataFrame, split: str, allow_test: bool = False) -> pd.DataFrame:
    """Return the rows of one split, and keep the test split locked.

    Looking at test before all choices are made would make the final score too
    optimistic, so using it must be a deliberate act in Sprint 4.
    """
    if split not in SPLIT_SHARES:
        raise DataError(f"Unknown split: {split!r}")
    if split == "test" and not allow_test:
        raise DataError("The test split is locked until Sprint 4.")
    rows = table[table["split"] == split].reset_index(drop=True)
    synthetic = rows["is_synthetic"].astype(str).str.lower() != "false"
    if split != "train" and synthetic.any():
        raise DataError(f"Synthetic images are allowed in train only, but {split} has some.")
    return rows


def keep_few_floods(table: pd.DataFrame, few_floods: pd.DataFrame, count: int) -> pd.DataFrame:
    """Remove every train flood photo except the first `count` of the fixed list.

    They are removed before the dataset is built, so no other flood photo can be drawn.
    """
    allowed = few_floods["path"].iloc[:count]
    train_flood = (table["split"] == "train") & (table["class"] == "flood")
    return table[~train_flood | table["path"].isin(allowed)].reset_index(drop=True)


class PhotoDataset(Dataset):
    """Give (image tensor, class number) for each row of one split."""

    def __init__(
        self, table: pd.DataFrame, split: str, root: Path, transform, allow_test: bool = False
    ):
        self.rows = select_split(table, split, allow_test)
        unknown = set(self.rows["class"]) - set(CLASSES)
        if unknown:
            raise DataError(f"Unknown classes: {sorted(unknown)}")
        self.files = [root / processed_path(path) for path in self.rows["path"]]
        missing = [path for path in self.files if not path.exists()]
        if missing:
            raise DataError(
                f"{len(missing)} prepared images are missing, for example {missing[0]}. "
                "Run 'python -m skyrescue.train.prepare' first."
            )
        # The position in CLASSES is the class number, everywhere in the project.
        self.labels = [CLASSES.index(name) for name in self.rows["class"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.transform(load_image(self.files[index])), self.labels[index]


# --- Transforms -----------------------------------------------------------------------


def to_model_input() -> list:
    """Scale pixels the way the pretrained network saw them on ImageNet."""
    return [v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]


def plain_transform() -> v2.Compose:
    """No randomness, so every validation run sees exactly the same pixels."""
    return v2.Compose(
        [v2.ToImage(), v2.Resize(SHORTER_SIDE), v2.CenterCrop(CROP), *to_model_input()]
    )


def train_transform(arm: str) -> v2.Compose:
    """Arm A trains on plain images. Arm B sees a slightly different version every time.

    No vertical flip in B: many photos show the sky, and the sky is never at the bottom.
    """
    if arm == "A":
        return plain_transform()
    values = TRAIN_TRANSFORMS[arm]
    return v2.Compose(
        [
            v2.ToImage(),
            v2.RandomResizedCrop(CROP, scale=tuple(values["crop_scale"])),
            v2.RandomHorizontalFlip(values["flip"]),
            v2.RandomRotation(
                values["degrees"], interpolation=InterpolationMode.BILINEAR, fill=MEAN_COLOUR
            ),
            v2.ColorJitter(
                brightness=values["brightness"],
                contrast=values["contrast"],
                saturation=values["saturation"],
            ),
            *to_model_input(),
        ]
    )


# --- Sampler and loaders --------------------------------------------------------------


def balanced_sampler(
    labels: list[int], generator: torch.Generator, epoch_size: int
) -> WeightedRandomSampler:
    """Draw every class equally often, although most photos are "normal".

    Each image's weight is 1 / (size of its class), so the weights of every
    class add up to the same total. Small-class photos are drawn several times.
    """
    counts = np.bincount(labels, minlength=len(CLASSES))
    weights = [1.0 / counts[label] for label in labels]
    return WeightedRandomSampler(
        weights, num_samples=epoch_size, replacement=True, generator=generator
    )


def seed_worker(worker_id: int) -> None:
    """Give python and numpy in each worker their own repeatable seed. Torch does its own."""
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def seeded_generator(seed: int) -> torch.Generator:
    """Make a private random source, so other random calls cannot disturb it."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def make_loaders(
    table: pd.DataFrame,
    root: Path,
    arm: str,
    seed: int,
    batch_size: int,
    workers: int,
    few_floods: pd.DataFrame | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Build the train and validation loaders. Arms A and B draw the same images in the same order.

    B50 and B20 have fewer photos, but an epoch stays as long as in arm B. Otherwise they would
    also train for fewer steps, and we could not tell which of the two made the difference.
    """
    epoch_size = len(select_split(table, "train"))
    if arm in FEW_FLOOD_ARMS:
        if few_floods is None:
            raise DataError(f"Arm {arm} needs the list of few flood photos.")
        table = keep_few_floods(table, few_floods, FEW_FLOOD_ARMS[arm])
    train = PhotoDataset(table, "train", root, train_transform(arm))
    val = PhotoDataset(table, "val", root, plain_transform())
    shared = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
    }
    train_loader = DataLoader(
        train,
        sampler=balanced_sampler(train.labels, seeded_generator(seed), epoch_size),
        generator=seeded_generator(seed + 1),  # seeds the workers
        **shared,
    )
    val_loader = DataLoader(val, shuffle=False, generator=seeded_generator(seed), **shared)
    return train_loader, val_loader
