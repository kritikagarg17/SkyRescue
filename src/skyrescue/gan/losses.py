"""The training rules: what counts as good, the pool of old fakes, and the learning rate."""

import numpy as np
import torch
from torch.nn import functional

REAL, FAKE = 1.0, 0.0


def judge_loss(scores: torch.Tensor, target: float) -> torch.Tensor:
    """Least-squares GAN loss: the squared distance between the scores and the wanted answer.

    Unlike the classic log loss, it still gives a useful push when a judge is already very sure.
    """
    return functional.mse_loss(scores.float(), torch.full_like(scores.float(), target))


def picture_loss(made: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
    """Average pixel difference. Compared with squares, it gives less blurry pictures."""
    return functional.l1_loss(made.float(), wanted.float())


def discriminator_loss(real_scores: torch.Tensor, fake_scores: torch.Tensor) -> torch.Tensor:
    """Real pieces should score 1, fakes 0. Half, so the judge learns slower than the painter."""
    return (judge_loss(real_scores, REAL) + judge_loss(fake_scores, FAKE)) / 2


class FakePool:
    """Keep 50 old fakes and often show the discriminator one of those.

    It then remembers earlier tricks, instead of only chasing the generator's newest one.
    """

    def __init__(self, size: int, seed: int):
        self.size = size
        self.fakes: list[torch.Tensor] = []
        self.random = np.random.default_rng(seed)

    def swap(self, fake: torch.Tensor) -> torch.Tensor:
        """Store the new fake. Half of the time, give back an old one in exchange."""
        fake = fake.detach()
        if len(self.fakes) < self.size:
            self.fakes.append(fake)
            return fake
        if self.random.random() < 0.5:
            return fake
        place = int(self.random.integers(self.size))
        old, self.fakes[place] = self.fakes[place], fake
        return old

    def state(self) -> dict:
        return {
            "fakes": [fake.cpu() for fake in self.fakes],
            "random": self.random.bit_generator.state,
        }

    def load(self, state: dict, device: torch.device) -> None:
        self.fakes = [fake.to(device) for fake in state["fakes"]]
        self.random.bit_generator.state = state["random"]


def learning_rate(step: int, steps: int, start: float) -> float:
    """Stay constant for the first half, then fall in a straight line to 0 at the last step.

    Large steps find the style first. Small steps at the end calm the training down.
    """
    half = steps // 2
    return start if step <= half else start * (steps - step) / (steps - half)


def augment(pictures: torch.Tensor) -> torch.Tensor:
    """Change colours, shift and cover a part, in a way that gradients can pass through.

    Only attempt 2 uses this. With just 50 flood photos the discriminator can learn them by heart.
    It gets real AND fake pictures only in changed form, so the changes are no clue for "fake", and
    the generator is not taught to paint them.
    """
    count, _, height, width = pictures.shape
    device = pictures.device
    pictures = pictures.float()

    def strength() -> torch.Tensor:
        return torch.rand(count, 1, 1, 1, device=device)

    # Colour: brightness, then saturation, then contrast.
    pictures = pictures + strength() - 0.5
    grey = pictures.mean(dim=1, keepdim=True)
    pictures = grey + (pictures - grey) * 2 * strength()
    middle = pictures.mean(dim=(1, 2, 3), keepdim=True)
    pictures = middle + (pictures - middle) * (0.5 + strength())

    # Translation: move by up to 1/8 of the size. The empty edge becomes grey (0).
    most_y, most_x = height // 8, width // 8
    top = int(torch.randint(2 * most_y + 1, (1,)))
    left = int(torch.randint(2 * most_x + 1, (1,)))
    padded = functional.pad(pictures, (most_x, most_x, most_y, most_y))
    pictures = padded[:, :, top : top + height, left : left + width]

    # Cutout: cover a square of half the size, with its centre anywhere.
    y, x = int(torch.randint(height, (1,))), int(torch.randint(width, (1,)))
    mask = torch.ones(1, 1, height, width, device=device)
    mask[
        :,
        :,
        max(0, y - height // 4) : y + height // 4,
        max(0, x - width // 4) : x + width // 4,
    ] = 0
    return pictures * mask
