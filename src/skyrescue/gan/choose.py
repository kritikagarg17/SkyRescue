"""Record which generator snapshot a person chose from the grids, and why.

The grids show train photos only, and no classifier has seen a fake yet. So the choice cannot be
bent towards a good score.

Run with: python -m skyrescue.gan.choose --out FOLDER --snapshot N --reason "..."
"""

import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch

from skyrescue.data.common import DataError, file_hash, run_command
from skyrescue.gan.common import (
    CHOICE_FILE,
    FAKE_DIR,
    attempt_folder,
    gan_parser,
    read_finished_config,
    replace_safely,
    snapshot_path,
)
from skyrescue.gan.networks import Generator
from skyrescue.train.run import read_json, write_json

MIN_WORDS = 4  # enough for one observation, such as "the water follows the streets"
PLACEHOLDERS = (
    "your own sentence",
    "your sentence",
    "your reason",
    "your own words",
    "reason here",
    "what you saw",
    "placeholder",
    "lorem ipsum",
    "todo",
    "tbd",
)


def check_reason(reason: str) -> None:
    """Refuse a reason that nobody wrote. In attempt 1 the example text was saved by mistake."""
    words = re.findall(r"[^\W\d_]{2,}", reason.lower())
    text = " ".join(words)
    if len(set(words)) < MIN_WORDS or any(example in text for example in PLACEHOLDERS):
        raise DataError(
            f"Write down your own reason in at least {MIN_WORDS} different words: what did you see "
            "in the grids?"
        )


def choose(out: Path, attempt: int, snapshot: int, reason: str) -> None:
    """Save the choice. Once fakes exist it is locked, or we could pick the nicest fakes."""
    folder = attempt_folder(out, attempt)
    config = read_finished_config(folder)
    if snapshot not in config["snapshots"]:
        raise DataError(f"No snapshot {snapshot}. Choose one of {config['snapshots']}.")
    path = folder / CHOICE_FILE
    old = read_json(path) if path.is_file() else {}
    if (old.get("snapshot"), old.get("reason")) == (snapshot, reason.strip()):
        print(f"Snapshot {snapshot} was already chosen.")
        return
    if (folder / FAKE_DIR).is_dir():
        raise DataError(
            f"Fakes were already made, so the choice of {old.get('snapshot')} is locked."
        )
    check_reason(reason)  # not earlier, so that the finished attempt 1 still works as before
    choice = {
        "snapshot": snapshot,
        "reason": reason.strip(),
        "sha256": file_hash(snapshot_path(folder, snapshot), "sha256"),
        "chosen_at": datetime.now(UTC).isoformat(),
    }
    replace_safely(path, lambda part: write_json(choice, part))
    print(f"Saved: snapshot {snapshot}. Next: python -m skyrescue.gan.generate")


def load_chosen_generator(folder: Path) -> tuple[Generator, dict]:
    """Load the chosen snapshot, and stop if its file is not the one that was chosen."""
    config = read_finished_config(folder)
    if not (folder / CHOICE_FILE).is_file():
        raise DataError("No snapshot is chosen yet. Run 'python -m skyrescue.gan.choose' first.")
    choice = read_json(folder / CHOICE_FILE)
    path = snapshot_path(folder, choice["snapshot"])
    if not path.is_file() or file_hash(path, "sha256") != choice["sha256"]:
        raise DataError(f"{path} is missing or was changed after it was chosen.")
    generator = Generator(config["blocks"], config["width"])
    generator.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return generator.to(device).eval(), choice


def main(argv: list[str] | None = None) -> int:
    parser = gan_parser("Record the chosen snapshot.")
    parser.add_argument("--snapshot", type=int, required=True)
    parser.add_argument("--reason", required=True, help="what you saw in the grids")
    args = parser.parse_args(argv)
    return run_command(lambda: choose(args.out, args.attempt, args.snapshot, args.reason))


if __name__ == "__main__":
    sys.exit(main())
