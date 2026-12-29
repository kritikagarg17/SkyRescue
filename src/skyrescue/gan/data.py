"""Decide which photos the GAN may see, and cut random pieces from them.

Every photo is opened through AllowedPhotos. It refuses everything that is not on the list, so a
validation or test photo cannot reach the GAN, not even by mistake.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from skyrescue.data.common import SEED, SPLIT_CSV, DataError, read_table
from skyrescue.data.few_floods import read_few_floods
from skyrescue.data.inspect import load_image
from skyrescue.train.prepare import processed_path

FLIP_CHANCE = 0.5
NORMAL_STREAM, FLOOD_STREAM, CROP_STREAM = 1, 2, 3  # keeps the three random choices independent


# --- Which photos ---------------------------------------------------------------------


def choose_normals(split: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Return one real train photo from every group that holds only normal photos.

    Near-copies teach nothing new. A group that also holds a disaster photo is left out, because its
    "normal" photo shows nearly the same scene. One of them is a flood outside our list of 50.
    """
    pure = split.groupby("group_id")["class"].transform(lambda names: (names == "normal").all())
    real = split["is_synthetic"].str.lower() == "false"
    rows = split[pure & real & (split["split"] == "train")].sort_values("path")
    random = np.random.default_rng(seed)
    chosen = [group.iloc[random.integers(len(group))] for _, group in rows.groupby("group_id")]
    return pd.DataFrame(chosen, columns=split.columns).reset_index(drop=True)


def read_gan_photos(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return the whole split, the normal photos for the GAN and the 50 flood photos."""
    split = read_table(root / SPLIT_CSV, made_by="split --threshold N")
    return split, choose_normals(split), read_few_floods(root, split)


class AllowedPhotos:
    """Open prepared photos, but only those the GAN may see."""

    def __init__(self, root: Path, normals: pd.DataFrame, floods: pd.DataFrame):
        self.root = root
        self.normals = normals["path"].tolist()
        self.floods = floods["path"].tolist()
        self.allowed = {*self.normals, *self.floods}
        missing = [path for path in self.allowed if not self.file(path).is_file()]
        if missing:
            raise DataError(
                f"{len(missing)} prepared images are missing, for example {min(missing)}. "
                "Run 'python -m skyrescue.train.prepare' first."
            )

    def file(self, path: str) -> Path:
        return self.root / processed_path(path)

    def open(self, path: str) -> Image.Image:
        if path not in self.allowed:
            raise DataError(f"The GAN is not allowed to use this photo: {path}")
        return load_image(self.file(path))


# --- Pictures and tensors -------------------------------------------------------------


def to_tensor(image: Image.Image) -> torch.Tensor:
    """Turn a photo into numbers from -1 to 1, the range that the generator's tanh gives back."""
    pixels = np.array(image, dtype=np.float32)
    return torch.from_numpy(pixels).permute(2, 0, 1) / 127.5 - 1


def to_image(tensor: torch.Tensor) -> Image.Image:
    """Turn a generator's answer back into a photo."""
    pixels = ((tensor.detach().float().cpu() + 1) * 127.5).round().clamp(0, 255)
    return Image.fromarray(pixels.to(torch.uint8).permute(1, 2, 0).numpy())


# --- Training pieces ------------------------------------------------------------------


def photo_for_step(count: int, step: int, seed: int, stream: int) -> int:
    """Say which photo a step uses: all photos once in random order, then all again."""
    number_of_pass, place = divmod(step - 1, count)
    order = np.random.default_rng([seed, stream, number_of_pass]).permutation(count)
    return int(order[place])


def random_piece(image: Image.Image, size: int, random: np.random.Generator) -> torch.Tensor:
    """Cut out a random square and mirror it half of the time. Its scale stays the same."""
    left = int(random.integers(image.width - size + 1))
    top = int(random.integers(image.height - size + 1))
    piece = image.crop((left, top, left + size, top + size))
    return to_tensor(ImageOps.mirror(piece) if random.random() < FLIP_CHANCE else piece)


class TrainingPieces(Dataset):
    """Give one normal and one flood piece for every step that is left.

    The choice depends only on the seed and the number of the step. So training that continues after
    a disconnect sees exactly what it would have seen without one.
    """

    def __init__(self, photos: AllowedPhotos, seed: int, crop: int, first: int, last: int):
        self.photos, self.seed, self.crop = photos, seed, crop
        self.steps = range(first, last + 1)

    def __len__(self) -> int:
        return len(self.steps)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        step = self.steps[index]
        random = np.random.default_rng([self.seed, CROP_STREAM, step])
        pieces = []
        for paths, stream in (
            (self.photos.normals, NORMAL_STREAM),
            (self.photos.floods, FLOOD_STREAM),
        ):
            path = paths[photo_for_step(len(paths), step, self.seed, stream)]
            pieces.append(random_piece(self.photos.open(path), self.crop, random))
        return pieces[0], pieces[1]
