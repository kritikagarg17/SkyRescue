"""Train the CycleGAN. Running the same command again continues where it stopped.

Run with: python -m skyrescue.gan.train --out FOLDER [--attempt 2] [--smoke] [--hours N]
"""

import itertools
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from skyrescue.data.common import (
    FEW_FLOODS_CSV,
    SEED,
    SPLIT_CSV,
    DataError,
    file_hash,
    run_command,
    write_table,
)
from skyrescue.gan.common import (
    CHECKPOINT_FILE,
    CONFIG_FILE,
    DONE_FILE,
    LOSSES_FILE,
    REVIEW_FILE,
    SESSIONS_FILE,
    WATCH_FILE,
    attempt_folder,
    gan_parser,
    grid_path,
    replace_safely,
    snapshot_path,
)
from skyrescue.gan.data import (
    AllowedPhotos,
    TrainingPieces,
    floodable_hash,
    read_gan_photos,
    to_image,
    to_tensor,
)
from skyrescue.gan.losses import (
    REAL,
    FakePool,
    augment,
    discriminator_loss,
    judge_loss,
    learning_rate,
    picture_loss,
)
from skyrescue.gan.networks import Discriminator, Generator, repaint, set_start_weights
from skyrescue.gan.watch import JPEG_QUALITY, draw_grid, find_warnings, measure_fakes
from skyrescue.train.dataset import seeded_generator
from skyrescue.train.run import (
    describe_environment,
    read_json,
    set_seeds,
    smoke_folder,
    write_json,
)

# Chosen before any picture was seen.
SETTINGS = {
    "steps": 40_000,
    "save_every": 2_000,
    "snapshots": [20_000, 25_000, 30_000, 35_000, 40_000],
    "crop": 192,
    "batch_size": 1,
    "learning_rate": 2e-4,
    "betas": [0.5, 0.999],
    "cycle_weight": 10,
    "identity_weight": 5,
    "pool_size": 50,
    "blocks": 6,
    "width": 64,
    "grid_photos": 12,
    "seed": SEED,
}
SMOKE_SETTINGS = {"steps": 20, "save_every": 10, "snapshots": [10, 20]}
SMOKE_TIME_AFTER = 5
WORKERS = 2  # not a setting: the pieces depend on the step only, so workers change nothing
TIME_AFTER = 200
SMALLEST_SCALE = 1e-3  # the scaler halves its factor whenever gradients overflow
LOSS_NAMES = [
    "gan_flood",
    "gan_normal",
    "cycle_normal",
    "cycle_flood",
    "identity_flood",
    "identity_normal",
    "generator_total",
    "discriminator_flood",
    "discriminator_normal",
]


# --- 1. The model and one training step -----------------------------------------------


class CycleGan:
    """Two painters, two judges, and everything needed to train them."""

    def __init__(self, config: dict, device: torch.device):
        self.config, self.device = config, device
        size = {"blocks": config["blocks"], "width": config["width"]}
        self.networks = {
            "to_flood": Generator(**size),
            "to_normal": Generator(**size),
            "judge_flood": Discriminator(config["width"]),
            "judge_normal": Discriminator(config["width"]),
        }
        for network in self.networks.values():
            set_start_weights(network).to(device)
        self.painters = [self.networks["to_flood"], self.networks["to_normal"]]
        self.judges = [self.networks["judge_flood"], self.networks["judge_normal"]]
        self.optimizers = {
            name: torch.optim.Adam(
                itertools.chain(*(network.parameters() for network in networks)),
                lr=config["learning_rate"],
                betas=tuple(config["betas"]),
            )
            for name, networks in (("painters", self.painters), ("judges", self.judges))
        }
        # Each optimizer has its own scaler, because their gradients differ a lot in size.
        self.scalers = {
            name: torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
            for name in self.optimizers
        }
        self.pools = {
            "flood": FakePool(config["pool_size"], config["seed"]),
            "normal": FakePool(config["pool_size"], config["seed"] + 1),
        }

    def judge(self, name: str, pictures: torch.Tensor) -> torch.Tensor:
        """Attempt 2 changes everything a judge sees, real and fake alike."""
        return self.networks[name](augment(pictures) if self.config["augment"] else pictures)

    def update(self, name: str, loss: torch.Tensor, step: int) -> None:
        """Improve one pair of networks, and stop if the loss is no longer a number."""
        if not torch.isfinite(loss):
            raise DataError(
                f"Training failed at step {step}: the loss of the {name} is not finite. "
                "The last checkpoint is still good. Report this instead of changing settings."
            )
        optimizer, scaler = self.optimizers[name], self.scalers[name]
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scaler.is_enabled() and scaler.get_scale() < SMALLEST_SCALE:
            raise DataError(f"Training failed at step {step}: the gradients are never finite.")

    def painter_losses(
        self, normal: torch.Tensor, flood: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Paint in all directions and return the painters' losses and both fakes."""
        to_flood, to_normal = self.painters
        fake_flood, fake_normal = to_flood(normal), to_normal(flood)
        losses = {
            # Fool the judges: they should call the fakes real.
            "gan_flood": judge_loss(self.judge("judge_flood", fake_flood), REAL),
            "gan_normal": judge_loss(self.judge("judge_normal", fake_normal), REAL),
            # There and back again must give the first photo, so the scene cannot be replaced.
            "cycle_normal": picture_loss(to_normal(fake_flood), normal),
            "cycle_flood": picture_loss(to_flood(fake_normal), flood),
            # A photo that already looks right should stay as it is. This protects the colours.
            "identity_flood": picture_loss(to_flood(flood), flood),
            "identity_normal": picture_loss(to_normal(normal), normal),
        }
        losses["generator_total"] = (
            losses["gan_flood"]
            + losses["gan_normal"]
            + self.config["cycle_weight"] * (losses["cycle_normal"] + losses["cycle_flood"])
            + self.config["identity_weight"]
            * (losses["identity_flood"] + losses["identity_normal"])
        )
        return losses, fake_flood, fake_normal

    def train_step(self, normal: torch.Tensor, flood: torch.Tensor, step: int) -> list[float]:
        """Improve the painters once, then the judges once. Return all losses."""
        rate = learning_rate(step, self.config["steps"], self.config["learning_rate"])
        for optimizer in self.optimizers.values():
            for group in optimizer.param_groups:
                group["lr"] = rate
        autocast = {"device_type": self.device.type, "enabled": self.device.type == "cuda"}

        for judge in self.judges:
            judge.requires_grad_(False)  # they give advice now, but do not learn from it
        with torch.amp.autocast(**autocast):
            losses, fake_flood, fake_normal = self.painter_losses(normal, flood)
        self.update("painters", losses["generator_total"], step)

        for judge in self.judges:
            judge.requires_grad_(True)
        old_flood = self.pools["flood"].swap(fake_flood)
        old_normal = self.pools["normal"].swap(fake_normal)
        with torch.amp.autocast(**autocast):
            losses["discriminator_flood"] = discriminator_loss(
                self.judge("judge_flood", flood), self.judge("judge_flood", old_flood)
            )
            losses["discriminator_normal"] = discriminator_loss(
                self.judge("judge_normal", normal), self.judge("judge_normal", old_normal)
            )
        # The two judges share no weights, so adding their losses mixes nothing.
        self.update("judges", losses["discriminator_flood"] + losses["discriminator_normal"], step)
        return torch.stack([losses[name].detach() for name in LOSS_NAMES]).tolist()

    def state(self) -> dict:
        """Collect everything that influences the next step."""
        parts = {**self.networks, **self.optimizers}
        state = {name: part.state_dict() for name, part in parts.items()}
        state["scalers"] = {name: scaler.state_dict() for name, scaler in self.scalers.items()}
        state["pools"] = {name: pool.state() for name, pool in self.pools.items()}
        state["random_cpu"] = torch.get_rng_state()
        state["random_gpu"] = torch.cuda.get_rng_state_all() if self.device.type == "cuda" else []
        return state

    def load(self, state: dict) -> None:
        for name, part in {**self.networks, **self.optimizers}.items():
            part.load_state_dict(state[name])
        for name, scaler in self.scalers.items():
            scaler.load_state_dict(state["scalers"][name])
        for name, pool in self.pools.items():
            pool.load(state["pools"][name], self.device)
        torch.set_rng_state(state["random_cpu"])
        if self.device.type == "cuda" and state["random_gpu"]:
            torch.cuda.set_rng_state_all(state["random_gpu"])


# --- 2. Save and continue -------------------------------------------------------------


class Progress:
    """The number of finished steps, all losses so far, and the results of all checks.

    The tables live inside the checkpoint. So the CSV files can never have more or fewer steps than
    the networks have really been trained for.
    """

    def __init__(self) -> None:
        self.step = 0
        self.losses: list[list[float]] = []
        self.watch: list[dict] = []

    def save_tables(self, folder: Path) -> None:
        losses = pd.DataFrame(self.losses, columns=LOSS_NAMES)
        losses.insert(0, "step", range(1, len(losses) + 1))
        replace_safely(folder / LOSSES_FILE, lambda path: write_table(losses, path))
        watch = pd.DataFrame(self.watch)
        replace_safely(folder / WATCH_FILE, lambda path: write_table(watch, path))


def save_checkpoint(model: CycleGan, progress: Progress, folder: Path) -> None:
    """Replace the previous checkpoint only when the new one is completely written."""
    state = {
        **model.state(),
        "step": progress.step,
        "losses": torch.tensor(progress.losses, dtype=torch.float64),
        "watch": progress.watch,
    }
    replace_safely(folder / CHECKPOINT_FILE, lambda path: torch.save(state, path))


def load_checkpoint(model: CycleGan, folder: Path) -> Progress:
    """Continue from the checkpoint, or start at step 0 if there is none yet."""
    progress = Progress()
    path = folder / CHECKPOINT_FILE
    if not path.is_file():
        if grid_path(folder, 2 * model.config["save_every"]).is_file():
            raise DataError(
                f"{path} is missing although training was well under way. Look in the Google "
                "Drive trash before you start again, because a new start replaces the results."
            )
        return progress
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:  # a damaged file can fail in many ways
        raise DataError(
            f"{path} cannot be read ({type(error).__name__}). Right-click it in Google Drive and "
            "look for an older version, or restore one from the trash."
        ) from error
    model.load(state)
    progress.step = state["step"]
    progress.losses = state["losses"].tolist()
    progress.watch = state["watch"]
    return progress


def make_config(root: Path, attempt: int, settings: dict, smoke: bool) -> dict:
    """List everything that decides the result. Attempt 1 keeps exactly the keys it had."""
    config = {
        "attempt": attempt,
        "augment": attempt == 2,  # the change that was planned before attempt 1
        **settings,
        "split_sha256": file_hash(root / SPLIT_CSV, "sha256"),
        "few_floods_sha256": file_hash(root / FEW_FLOODS_CSV, "sha256"),
        "smoke": smoke,
    }
    if attempt == 2:  # the change that was decided after seeing attempt 1
        read_gan_photos(root, attempt)  # stops with a clear message if the list is missing
        config["floodable_sha256"] = floodable_hash(root)
    return config


def open_folder(folder: Path, config: dict) -> None:
    """Accept a folder only if it was started with the same settings, and log this session."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / CONFIG_FILE
    if path.is_file():
        saved = read_json(path)
        changed = [key for key in config if saved.get(key) != config[key]]
        if changed:
            raise DataError(f"{folder} was started with other settings: {', '.join(changed)}.")
    else:
        replace_safely(path, lambda part: write_json(config, part))


def log_session(folder: Path, step: int) -> None:
    """Remember which code and GPU trained which part, because Colab may change them."""
    path = folder / SESSIONS_FILE
    sessions = read_json(path)["sessions"] if path.is_file() else []
    sessions.append({"after_step": step, **describe_environment()})
    replace_safely(path, lambda part: write_json({"sessions": sessions}, part))


def check_attempt_allowed(out: Path, attempt: int) -> None:
    """Allow the second attempt only after an honest "failed" for the first."""
    if attempt == 1:
        return
    review = attempt_folder(out, 1) / REVIEW_FILE
    if not review.is_file():
        raise DataError(f"Attempt 2 needs the review of attempt 1, but {review} is missing.")
    if read_json(review)["passed"]:
        raise DataError("Attempt 1 passed its review, so there is no second attempt.")


# --- 3. The whole training ------------------------------------------------------------


def look_at_progress(
    model: CycleGan, photos: AllowedPhotos, paths: list[str], step: int, folder: Path
) -> dict:
    """Paint the same photos every time, save them as a grid and check for known failures."""
    rows = []
    for path in paths:
        original = photos.open(path)
        flood = repaint(model.networks["to_flood"], to_tensor(original))
        back = repaint(model.networks["to_normal"], flood)
        rows.append((original, to_image(flood), to_image(back)))
    grid = draw_grid(rows, step)
    replace_safely(
        grid_path(folder, step),
        lambda path: grid.save(path, format="JPEG", quality=JPEG_QUALITY),
    )
    measured = measure_fakes([row[0] for row in rows], [row[1] for row in rows])
    for warning in find_warnings(**measured):
        print(f"  WARNING at step {step}: {warning}")
    return {"step": step, **measured}


def choose_grid_photos(normals: list[str], count: int, seed: int) -> list[str]:
    """Fix the photos of the grids, so that two grids differ only because of the training."""
    order = np.random.default_rng(seed).permutation(len(normals))
    return [normals[place] for place in order[:count]]


def train(
    root: Path,
    out: Path,
    attempt: int = 1,
    smoke: bool = False,
    settings: dict | None = None,
    stop_at: int | None = None,
    workers: int = WORKERS,
    hours: float | None = None,
) -> Path:
    """Train or continue one attempt and return its folder.

    stop_at imitates a disconnect. hours ends the session cleanly after a save, before a service
    such as Kaggle ends it by force.
    """
    session_start = last_save = time.perf_counter()
    settings = {**SETTINGS, **(settings or {}), **(SMOKE_SETTINGS if smoke else {})}
    if not smoke:
        check_attempt_allowed(out, attempt)
    folder = attempt_folder(out, attempt)
    config = make_config(root, attempt, settings, smoke)
    open_folder(folder, config)
    if (folder / DONE_FILE).is_file():
        print(f"{folder.name}: training is already finished, nothing to do.")
        return folder

    _, normals, floods = read_gan_photos(root, attempt)
    photos = AllowedPhotos(root, normals, floods)
    print(f"The GAN sees {len(normals)} normal and {len(floods)} flood photos, all from train.")
    grid_photos = choose_grid_photos(photos.normals, config["grid_photos"], config["seed"])

    set_seeds(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CycleGan(config, device)
    progress = load_checkpoint(model, folder)
    log_session(folder, progress.step)
    first, last = progress.step + 1, min(stop_at or config["steps"], config["steps"])
    print(f"Steps {first} to {last} of {config['steps']} on {device.type}.")

    loader = DataLoader(
        TrainingPieces(photos, config["seed"], config["crop"], first, last),
        batch_size=config["batch_size"],
        num_workers=workers,
        pin_memory=device.type == "cuda",
        generator=seeded_generator(config["seed"]),  # leaves the saved random state alone
    )
    time_after = SMOKE_TIME_AFTER if smoke else TIME_AFTER
    start = time.perf_counter()
    for step, (normal, flood) in enumerate(loader, start=first):
        progress.losses.append(model.train_step(normal.to(device), flood.to(device), step))
        progress.step = step
        if step - first + 1 == time_after:
            seconds = time.perf_counter() - start
            hours = seconds / time_after * (config["steps"] - step) / 3600
            print(
                f"  Measured: {seconds:.0f} seconds for {time_after} steps. "
                f"Estimated time left: about {hours:.1f} hours."
            )
        if step in config["snapshots"]:
            weights = model.networks["to_flood"].state_dict()
            replace_safely(
                snapshot_path(folder, step),
                lambda path, weights=weights: torch.save(weights, path),
            )
        if step % config["save_every"] == 0 or step == config["steps"]:
            progress.watch.append(look_at_progress(model, photos, grid_photos, step, folder))
            save_checkpoint(model, progress, folder)
            progress.save_tables(folder)
            recent = np.mean(progress.losses[-config["save_every"] :], axis=0)
            shown = ", ".join(f"{n} {v:.3f}" for n, v in zip(LOSS_NAMES, recent, strict=True))
            print(f"  Step {step} saved. Average losses: {shown}")
            now = time.perf_counter()
            block, last_save = now - last_save, now
            # Stop now if the next save would probably come too late.
            if hours and step < config["steps"] and now - session_start + block > hours * 3600:
                print(f"Stopped after step {step}: the {hours:g} hours are used up. Run again.")
                break

    if progress.step == config["steps"]:
        progress.save_tables(folder)  # again, in case the last session stopped just before
        (folder / DONE_FILE).write_text(datetime.now(UTC).isoformat() + "\n", encoding="utf-8")
        print(f"Done: {config['steps']} steps. Look at the grids in {grid_path(folder, 0).parent}")
    return folder


def smoke_test(root: Path, out: Path, attempt: int, settings: dict | None = None) -> Path:
    """Train a few steps, stop, and continue, to find problems before the long training."""
    out = smoke_folder(out)
    shutil.rmtree(attempt_folder(out, attempt), ignore_errors=True)  # only our own smoke files
    half = SMOKE_SETTINGS["save_every"]
    train(root, out, attempt, smoke=True, settings=settings, stop_at=half)
    folder = train(root, out, attempt, smoke=True, settings=settings)
    print("This was a smoke run. Its pictures mean nothing and must not be reported.")
    return folder


def main(argv: list[str] | None = None) -> int:
    parser = gan_parser("Train the CycleGAN, or continue its training.")
    parser.add_argument(
        "--smoke", action="store_true", help="very short test run, saved in FOLDER_smoke"
    )
    parser.add_argument(
        "--hours", type=float, help="stop after the last save that fits into this many hours"
    )
    args = parser.parse_args(argv)
    if args.smoke:
        return run_command(lambda: smoke_test(args.root, args.out, args.attempt))
    return run_command(lambda: train(args.root, args.out, args.attempt, hours=args.hours))


if __name__ == "__main__":
    sys.exit(main())
