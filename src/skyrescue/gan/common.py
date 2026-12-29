"""Names, folders and small helpers shared by all GAN commands."""

import argparse
import os
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from skyrescue.data.common import DataError, make_parser
from skyrescue.train.run import read_json

ATTEMPTS = (1, 2)  # fixed before training: there is no third attempt

# Chosen by a person for attempt 2. It lives in git, because it decides what the GAN sees.
FLOODABLE_CSV = Path("splits/floodable_v1.csv")

# Files inside the folder of one attempt.
CONFIG_FILE = "config.json"
SESSIONS_FILE = "sessions.json"
CHECKPOINT_FILE = "checkpoint.pt"
LOSSES_FILE = "losses.csv"
WATCH_FILE = "watch.csv"
DONE_FILE = "done"
CHOICE_FILE = "choice.json"
SYNTHETIC_FILE = "synthetic_v1.csv"
REVIEW_PHOTOS_FILE = "review_photos.csv"
REVIEW_FILE = "review.json"
GRID_DIR, SNAPSHOT_DIR, FAKE_DIR, SHEET_DIR = "grids", "snapshots", "fakes", "review_sheets"


def attempt_folder(out: Path, attempt: int) -> Path:
    return out / f"attempt{attempt}"


def grid_path(folder: Path, step: int) -> Path:
    return folder / GRID_DIR / f"grid_step_{step:06d}.jpg"


def snapshot_path(folder: Path, step: int) -> Path:
    return folder / SNAPSHOT_DIR / f"step_{step:06d}.pt"


def gan_parser(description: str) -> argparse.ArgumentParser:
    """Every GAN command finds its files with the same two options."""
    parser = make_parser(description)
    parser.add_argument(
        "--out", type=Path, required=True, help="GAN folder; it holds attempt1 and attempt2"
    )
    parser.add_argument("--attempt", type=int, choices=ATTEMPTS, default=1)
    return parser


def replace_safely(path: Path, write: Callable[[Path], None]) -> None:
    """Write under another name first, so a disconnect never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    write(temporary)
    os.replace(temporary, path)


def read_finished_config(folder: Path) -> dict:
    """Return the settings of a finished training. Smoke runs never count as results."""
    if not (folder / DONE_FILE).is_file():
        raise DataError(f"The training in {folder} is not finished yet.")
    config = read_json(folder / CONFIG_FILE)
    if config["smoke"]:
        raise DataError(f"{folder} is a smoke run. Its pictures mean nothing.")
    return config


def read_text_table(path: Path, made_by: str) -> pd.DataFrame:
    """Read a CSV as text, so that no hash is damaged by being read as a number."""
    if not path.is_file():
        raise DataError(f"{path} not found. Run 'python -m skyrescue.gan.{made_by}' first.")
    return pd.read_csv(path, dtype=str, keep_default_na=False)
