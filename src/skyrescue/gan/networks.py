"""The two kinds of networks in a CycleGAN: generators that repaint, discriminators that judge."""

import torch
from torch import nn
from torch.nn import functional

START_SPREAD = 0.02  # small random start weights, as in the CycleGAN paper


def convolution(inputs: int, outputs: int, size: int, stride: int = 1) -> nn.Sequential:
    """Convolution, instance norm, ReLU.

    Reflection padding mirrors the picture at its border, because black padding causes visible
    edges. Instance norm evens out each photo alone, which suits changes of style and batch size 1.
    """
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, size, stride=stride, padding=size // 2, padding_mode="reflect"),
        nn.InstanceNorm2d(outputs),
        nn.ReLU(),
    )


class ResidualBlock(nn.Module):
    """Learn only what to change. The input is added again, so details are easy to keep."""

    def __init__(self, channels: int):
        super().__init__()
        self.change = nn.Sequential(
            convolution(channels, channels, 3),
            nn.Conv2d(channels, channels, 3, padding=1, padding_mode="reflect"),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, picture: torch.Tensor) -> torch.Tensor:
        return picture + self.change(picture)


def upsample(inputs: int, outputs: int) -> nn.Sequential:
    """Double the size by repeating pixels, then smooth them with a convolution.

    The usual transposed convolution covers some pixels more often than others, which leaves a
    checkerboard pattern. A classifier could learn that pattern instead of the water.
    """
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"), convolution(inputs, outputs, 3)
    )


class Generator(nn.Module):
    """Repaint a photo: shrink it to a quarter, change it in the blocks, enlarge it again."""

    def __init__(self, blocks: int = 6, width: int = 64):
        super().__init__()
        self.layers = nn.Sequential(
            convolution(3, width, 7),
            convolution(width, 2 * width, 3, stride=2),
            convolution(2 * width, 4 * width, 3, stride=2),
            *(ResidualBlock(4 * width) for _ in range(blocks)),
            upsample(4 * width, 2 * width),
            upsample(2 * width, width),
            nn.Conv2d(width, 3, 7, padding=3, padding_mode="reflect"),
            nn.Tanh(),  # pixels from -1 to 1
        )

    def forward(self, picture: torch.Tensor) -> torch.Tensor:
        return self.layers(picture)


class Discriminator(nn.Module):
    """Judge many overlapping 70x70 pieces instead of the whole photo.

    Each number of the output answers "does this piece look real?" for one piece. That checks
    texture such as water, needs few weights, and gives many answers per photo.
    """

    def __init__(self, width: int = 64):
        super().__init__()
        layers = [nn.Conv2d(3, width, 4, stride=2, padding=1), nn.LeakyReLU(0.2)]
        for inputs, outputs, stride in ((1, 2, 2), (2, 4, 2), (4, 8, 1)):
            layers += [
                nn.Conv2d(inputs * width, outputs * width, 4, stride=stride, padding=1),
                nn.InstanceNorm2d(outputs * width),
                nn.LeakyReLU(0.2),
            ]
        layers.append(nn.Conv2d(8 * width, 1, 4, padding=1))
        self.layers = nn.Sequential(*layers)

    def forward(self, picture: torch.Tensor) -> torch.Tensor:
        return self.layers(picture)


def set_start_weights(network: nn.Module) -> nn.Module:
    """Start every convolution with small random weights."""
    for layer in network.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.normal_(layer.weight, 0.0, START_SPREAD)
            nn.init.zeros_(layer.bias)
    return network


@torch.no_grad()
def repaint(generator: nn.Module, photo: torch.Tensor) -> torch.Tensor:
    """Repaint one whole photo of any size and return the same size.

    The generator halves the size twice, so both sides must be multiples of 4. A few mirrored pixels
    are added and cut off again. Resizing instead would make the fake blurrier than a real photo.
    """
    height, width = photo.shape[-2:]
    device = next(generator.parameters()).device
    padded = functional.pad(photo[None].to(device), (0, -width % 4, 0, -height % 4), mode="reflect")
    return generator(padded)[0, :, :height, :width]
