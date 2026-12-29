"""Watch the training: a grid of the same photos every time, and two warnings.

The losses of a GAN do not show whether the pictures are good, because painter and judge improve
together. A person has to look. The warnings only help to notice two well-known failures early.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

# Both limits were fixed before the first training.
COLLAPSE_LIMIT = 0.25  # fakes differ from each other less than this share of what originals do
LAZY_LIMIT = 0.02  # average pixel change as a share of the full range
COMPARE_SIZE = (64, 64)  # small, so that the check is about the scene and not about grain
CELL, GAP, HEADER = (384, 288), 10, 40
TITLES = ("normal photo", "fake flood", "back to normal")
PHOTOS_PER_ROW = 2
JPEG_QUALITY = 90


def pixel_share(image: Image.Image, size: tuple[int, int] | None = None) -> np.ndarray:
    """Return the pixels from 0 to 1, if wanted in a common small size."""
    if size:
        image = image.resize(size, Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float64) / 255


def average_difference(images: list[Image.Image]) -> float:
    """Compare every picture with every other one and return the average pixel difference."""
    small = [pixel_share(image, COMPARE_SIZE) for image in images]
    pairs = [
        np.abs(small[first] - small[second]).mean()
        for first in range(len(small))
        for second in range(first + 1, len(small))
    ]
    return float(np.mean(pairs))


def measure_fakes(originals: list[Image.Image], fakes: list[Image.Image]) -> dict[str, float]:
    """Measure how different the fakes are from each other, and from their own originals."""
    changes = [
        np.abs(pixel_share(fake) - pixel_share(original)).mean()
        for original, fake in zip(originals, fakes, strict=True)
    ]
    # The tiny number only prevents a division by 0 if all originals are the same.
    variety = average_difference(fakes) / max(average_difference(originals), 1e-12)
    return {"variety": variety, "change": float(np.mean(changes))}


def find_warnings(variety: float, change: float) -> list[str]:
    """Turn the two measurements into sentences."""
    warnings = []
    if variety < COLLAPSE_LIMIT:
        warnings.append(
            f"Possible mode collapse: the fakes differ from each other only {variety:.0%} as much "
            f"as their originals do (limit {COLLAPSE_LIMIT:.0%})."
        )
    if change < LAZY_LIMIT:
        warnings.append(
            f"Possible lazy generator: the fakes differ from their originals by only {change:.1%} "
            f"(limit {LAZY_LIMIT:.0%})."
        )
    return warnings


def draw_grid(rows: list[tuple[Image.Image, ...]], step: int) -> Image.Image:
    """Draw normal, fake flood and back to normal next to each other. Nothing is cropped."""
    columns = PHOTOS_PER_ROW * len(TITLES)
    lines = -(-len(rows) // PHOTOS_PER_ROW)
    size = (columns * (CELL[0] + GAP) + GAP, 2 * HEADER + lines * (CELL[1] + GAP) + GAP)
    grid = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(size=24)
    draw.text((GAP, 5), f"Step {step}", fill="black", font=font)
    for column in range(columns):
        left = GAP + column * (CELL[0] + GAP)
        draw.text((left, HEADER), TITLES[column % len(TITLES)], fill="black", font=font)
    for place, pictures in enumerate(rows):
        for number, picture in enumerate(pictures):
            column = (place % PHOTOS_PER_ROW) * len(TITLES) + number
            left = GAP + column * (CELL[0] + GAP)
            top = 2 * HEADER + (place // PHOTOS_PER_ROW) * (CELL[1] + GAP)
            grid.paste(ImageOps.contain(picture, CELL), (left, top))
    return grid
