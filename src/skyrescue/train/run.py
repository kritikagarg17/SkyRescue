"""Train every arm with every seed, saving each finished run safely.

Run with: python -m skyrescue.train.run --arms A B --seeds 42 43 44 --out FOLDER
"""

import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from skyrescue.data.common import (
    CLASSES,
    FEW_FLOODS_CSV,
    SPLIT_CSV,
    DataError,
    file_hash,
    make_parser,
    read_table,
    run_command,
    write_table,
)
from skyrescue.data.few_floods import read_few_floods
from skyrescue.train.dataset import (
    CROP,
    FEW_FLOOD_ARMS,
    TRAIN_TRANSFORMS,
    make_loaders,
    select_split,
)
from skyrescue.train.metrics import compute_metrics
from skyrescue.train.model import PRETRAINED, build_model
from skyrescue.train.prepare import SHORTER_SIDE

# The same for all arms. Chosen before any result was seen.
SETTINGS = {
    "max_epochs": 15,
    "patience": 4,
    "batch_size": 32,
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "workers": 2,  # part of the settings, because it changes which random numbers are drawn
}
SMOKE_EPOCHS = 2
SMOKE_PER_CLASS = 8

CONFIG_FILE = "config.json"
ENVIRONMENT_FILE = "environment.json"
HISTORY_FILE = "history.csv"
CHECKPOINT_FILE = "best_model.pt"
PREDICTIONS_FILE = "val_predictions.csv"
METRICS_FILE = "metrics.json"
DONE_FILE = "done"
RESULT_FILES = [
    CONFIG_FILE,
    ENVIRONMENT_FILE,
    HISTORY_FILE,
    CHECKPOINT_FILE,
    PREDICTIONS_FILE,
    METRICS_FILE,
]


# --- 1. Describe a run ----------------------------------------------------------------


def make_config(
    arm: str,
    seed: int,
    split_sha256: str,
    settings: dict,
    pretrained: bool,
    smoke: bool,
    few_floods_sha256: str = "",
) -> dict:
    """List everything that decides the result. Between arms A and B only two entries differ.

    Only B50 and B20 get the entries about few floods. The configs of A and B stay exactly as they
    were in Sprint 1, so their finished runs are still accepted.
    """
    config = {
        "arm": arm,
        "train_transform": TRAIN_TRANSFORMS[arm],
        "seed": seed,
        "split_sha256": split_sha256,
        "classes": CLASSES,
        "model": "resnet18",
        "weights": str(PRETRAINED) if pretrained else "none",
        "shorter_side": SHORTER_SIDE,
        "crop": CROP,
        "optimizer": "AdamW",
        "loss": "cross-entropy without class weights",
        "sampler": "classes drawn equally, with replacement",
        **settings,
        "smoke": smoke,
    }
    if arm in FEW_FLOOD_ARMS:
        config |= {"train_floods": FEW_FLOOD_ARMS[arm], "few_floods_sha256": few_floods_sha256}
    return config


def git_commit() -> str:
    """Name the exact code version. "+changes" means edited files that are not committed."""

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()

    try:
        changed = git("status", "--porcelain", "--", ":/src")
        return git("rev-parse", "HEAD") + ("+changes" if changed else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def describe_environment() -> dict:
    """Record where a run happened. This never decides whether a finished run is skipped."""
    return {
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)",
    }


# --- 2. Finished, unfinished and changed runs -----------------------------------------


def run_name(arm: str, seed: int) -> str:
    return f"{arm}_seed{seed}"


def write_json(content: dict, path: Path) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def is_finished(folder: Path) -> bool:
    """Trust a run only if the marker, which is written last, and every result file exist."""
    return all((folder / name).is_file() for name in [*RESULT_FILES, DONE_FILE])


def find_unfinished(out: Path, configs: list[dict]) -> list[dict]:
    """Return the runs that still need training.

    A finished run made with other settings stops the command. Skipping it would
    quietly mix two experiments, and replacing it would destroy results.
    """
    unfinished = []
    for config in configs:
        folder = out / run_name(config["arm"], config["seed"])
        if not is_finished(folder):
            unfinished.append(config)
            continue
        saved = read_json(folder / CONFIG_FILE)
        changed = [key for key in config if saved.get(key) != config[key]]
        if changed:
            raise DataError(
                f"{folder} is finished but used different settings: {', '.join(changed)}. "
                "Choose another --out folder."
            )
        print(f"{folder.name}: already finished, skipped.")
    return unfinished


def clear_run(folder: Path) -> None:
    """Remove what an interrupted run left behind. The marker goes first.

    Only our own files are deleted, in case the folder holds something else.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for name in [DONE_FILE, *RESULT_FILES, CHECKPOINT_FILE + ".part"]:
        (folder / name).unlink(missing_ok=True)


# --- 3. Train one run -----------------------------------------------------------------


def set_seeds(seed: int) -> None:
    """Make random choices repeatable. GPU runs can still differ slightly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the GPU
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> float:
    """Show the model one epoch of batches and return the average loss.

    On a GPU, autocast does most maths in 16 bits, which is faster. Very small
    gradients would become 0 in 16 bits, so the scaler makes them larger first.
    """
    model.train()
    total = 0.0
    seen = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast(device.type, enabled=scaler.is_enabled()):
            loss = nn.functional.cross_entropy(model(images), labels)
        if not torch.isfinite(loss):
            raise DataError("Training failed: the loss is no longer a number.")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(labels)
        seen += len(labels)
    return total / seen


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the true classes, the five probabilities per image, and the average loss."""
    model.eval()
    all_labels, all_logits = [], []
    for images, labels in loader:
        with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(images.to(device))
        all_logits.append(logits.double().cpu())
        all_labels.append(labels)
    logits, labels = torch.cat(all_logits), torch.cat(all_labels)
    loss = nn.functional.cross_entropy(logits, labels).item()
    return labels.numpy(), logits.softmax(dim=1).numpy(), loss


def save_checkpoint(model: nn.Module, path: Path) -> None:
    """Replace the old best model only when the new one is completely written."""
    temporary = path.with_name(path.name + ".part")
    torch.save(model.state_dict(), temporary)
    os.replace(temporary, path)


def prediction_table(
    rows: pd.DataFrame, probabilities: np.ndarray, predicted: np.ndarray
) -> pd.DataFrame:
    """Keep every validation prediction, so the report never needs the model or a GPU."""
    table = pd.DataFrame({"path": rows["path"], "true_class": rows["class"]})
    table["predicted_class"] = [CLASSES[index] for index in predicted]
    for index, name in enumerate(CLASSES):
        table[f"prob_{name}"] = probabilities[:, index]
    return table


def print_time_estimate(seconds: float, config: dict, runs_after: int) -> None:
    """Estimate from a measured epoch. Early stopping can only make it shorter."""
    epochs_left = config["max_epochs"] - 1 + runs_after * config["max_epochs"]
    print(
        f"  Measured: {seconds:.0f} seconds per epoch. Longest remaining time for all runs: "
        f"about {epochs_left * seconds / 60:.0f} minutes."
    )


def train_run(
    config: dict,
    table: pd.DataFrame,
    root: Path,
    folder: Path,
    runs_after: int,
    few_floods: pd.DataFrame | None = None,
) -> None:
    """Train one arm with one seed, and keep the epoch with the best validation macro-F1."""
    clear_run(folder)
    write_json(config, folder / CONFIG_FILE)
    write_json(describe_environment(), folder / ENVIRONMENT_FILE)

    set_seeds(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = make_loaders(
        table,
        root,
        config["arm"],
        config["seed"],
        config["batch_size"],
        config["workers"],
        few_floods,
    )
    train_classes = train_loader.dataset.rows["class"]
    print(
        f"  Train: {len(train_classes)} photos, {(train_classes == 'flood').sum()} of them flood. "
        f"Drawn per epoch: {len(train_loader.sampler)}."
    )
    weights = None if config["weights"] == "none" else PRETRAINED
    model = build_model(weights).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    history = []
    best_score, best_epoch, best_probabilities = -1.0, 0, None
    for epoch in range(1, config["max_epochs"] + 1):
        start = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device)
        true, probabilities, val_loss = predict(model, val_loader, device)
        score = compute_metrics(true, probabilities.argmax(axis=1))["macro_f1"]
        if score > best_score:
            best_score, best_epoch, best_probabilities = score, epoch, probabilities
            save_checkpoint(model, folder / CHECKPOINT_FILE)
        seconds = time.perf_counter() - start

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": score,
                "seconds": round(seconds, 1),
            }
        )
        write_table(pd.DataFrame(history), folder / HISTORY_FILE)
        print(
            f"  Epoch {epoch}: train loss {train_loss:.3f}, val loss {val_loss:.3f}, "
            f"val macro-F1 {score:.3f}{' (best so far)' if epoch == best_epoch else ''}"
        )
        if epoch == 1:
            print_time_estimate(seconds, config, runs_after)
        if epoch - best_epoch >= config["patience"]:
            print(f"  Stopped: no better score for {config['patience']} epochs.")
            break

    predicted = best_probabilities.argmax(axis=1)
    write_table(
        prediction_table(val_loader.dataset.rows, best_probabilities, predicted),
        folder / PREDICTIONS_FILE,
    )
    metrics = {"best_epoch": best_epoch, **compute_metrics(true, predicted)}
    write_json(metrics, folder / METRICS_FILE)
    # Last of all, so a run with this file is always complete.
    (folder / DONE_FILE).write_text(datetime.now(UTC).isoformat() + "\n", encoding="utf-8")


# --- 4. All runs ----------------------------------------------------------------------


def take_smoke_rows(table: pd.DataFrame, few_floods: pd.DataFrame | None = None) -> pd.DataFrame:
    """Keep a few images per class: enough to prove the code works, too few to mean anything.

    B50 and B20 may only use listed flood photos, so some of those are kept as well.
    """
    keep = table.groupby(["split", "class"]).cumcount() < SMOKE_PER_CLASS
    if few_floods is not None:
        keep |= table["path"].isin(few_floods["path"].iloc[:SMOKE_PER_CLASS])
    return table[keep].reset_index(drop=True)


def smoke_folder(out: Path) -> Path:
    """Keep smoke results next to the real folder, never inside it."""
    return out.with_name(out.name + "_smoke")


def run_all(
    root: Path,
    out: Path,
    arms: list[str],
    seeds: list[int],
    smoke: bool = False,
    pretrained: bool = True,
    settings: dict | None = None,
) -> None:
    """Train all runs that are not finished yet, so the command is safe to repeat."""
    # Fixed order without repeats, so "--arms A A" does not train twice.
    arms, seeds = list(dict.fromkeys(arms)), list(dict.fromkeys(seeds))
    table = read_table(root / SPLIT_CSV, made_by="split --threshold N")
    few_floods, few_floods_sha256 = None, ""
    if set(arms) & set(FEW_FLOOD_ARMS):
        few_floods = read_few_floods(root, table)
        few_floods_sha256 = file_hash(root / FEW_FLOODS_CSV, "sha256")
    settings = {**SETTINGS, **(settings or {})}
    if smoke:
        out = smoke_folder(out)
        table = take_smoke_rows(table, few_floods)
        settings["max_epochs"] = SMOKE_EPOCHS
    split_sha256 = file_hash(root / SPLIT_CSV, "sha256")
    configs = [
        make_config(arm, seed, split_sha256, settings, pretrained, smoke, few_floods_sha256)
        for seed in seeds  # one seed for all arms first, so an early stop still compares arms
        for arm in arms
    ]
    # A smoke run tests today's code and machine, so an old one is never reused.
    todo = configs if smoke else find_unfinished(out, configs)

    print(
        f"Images in the split: {len(select_split(table, 'train'))} train, "
        f"{len(select_split(table, 'val'))} val."
    )
    for number, config in enumerate(todo, start=1):
        name = run_name(config["arm"], config["seed"])
        print(f"Run {number} of {len(todo)}: {name}")
        train_run(config, table, root, out / name, len(todo) - number, few_floods)
    print(f"Done: {len(configs)} runs are finished in {out}")
    if smoke:
        print("This was a smoke run. Its scores mean nothing and must not be reported.")


def main(argv: list[str] | None = None) -> int:
    parser = make_parser("Train the baseline classifier.")
    parser.add_argument("--arms", nargs="+", choices=list(TRAIN_TRANSFORMS), default=["A", "B"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--out", type=Path, required=True, help="folder for the results")
    parser.add_argument(
        "--smoke", action="store_true", help="very short test run, saved in FOLDER_smoke"
    )
    args = parser.parse_args(argv)
    return run_command(lambda: run_all(args.root, args.out, args.arms, args.seeds, args.smoke))


if __name__ == "__main__":
    sys.exit(main())
