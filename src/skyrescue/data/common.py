"""Names, paths and small helpers shared by the four data commands."""

import argparse
import hashlib
from collections.abc import Callable
from pathlib import Path

import pandas as pd

CLASSES = ["collapsed_building", "fire", "flood", "traffic", "normal"]
SPLIT_SHARES = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42

# All paths are relative to the project root.
RAW_DIR = Path("data/raw/aider")
INVENTORY_CSV = Path("data/interim/inventory.csv")
PAIRS_CSV = Path("data/interim/pairs.csv")
PREVIEW_PNG = Path("data/interim/pairs_preview.png")
INVENTORY_REPORT = Path("reports/inventory_summary.md")
SPLIT_CSV = Path("splits/split_v1.csv")
GOLDEN_CSV = Path("splits/golden_candidates.csv")
FEW_FLOODS_CSV = Path("splits/few_floods_v1.csv")
SPLIT_REPORT = Path("reports/split_summary.md")


class DataError(Exception):
    """A problem the user must fix. Shown as a short message, not a traceback."""


def make_parser(description: str) -> argparse.ArgumentParser:
    """Give every command the same --root option, so tests can use a temporary folder."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--root", type=Path, default=Path("."), help="project folder (default: current folder)"
    )
    return parser


def run_command(work: Callable[[], None]) -> int:
    """Run a command and turn a DataError into a clear message and exit code 1."""
    try:
        work()
    except DataError as error:
        print(f"ERROR: {error}")
        return 1
    return 0


def file_hash(path: Path, algorithm: str) -> str:
    """Hash a file's bytes in pieces, so a large zip does not fill the memory."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, algorithm).hexdigest()


def read_table(path: Path, made_by: str) -> pd.DataFrame:
    """Read one of our CSV files, saying which command creates it if it is missing.

    Everything is read as text: pandas would otherwise turn a hash such as
    "1234567890123456" or "12e4567890123456" into a number and damage it.
    """
    if not path.exists():
        raise DataError(f"{path} not found. Run 'python -m skyrescue.data.{made_by}' first.")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def write_table(table: pd.DataFrame, path: Path) -> None:
    """Write a CSV with the same line endings on Windows and Linux."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")


def write_text(text: str, path: Path) -> None:
    """Write a report with the same line endings on Windows and Linux."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def markdown_table(headers: list[str], rows: list[list]) -> str:
    """Build a markdown table, or say "None." so an empty section is not mistaken for a bug."""
    if not rows:
        return "None."
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)
