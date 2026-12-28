"""Grad-CAM: show which parts of a photo influenced the model's answer.

It shows influence only. It is not an exact outline of the fire or the water, and no proof that
the model looked at the right thing for the right reason.
"""

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

from skyrescue.demo.colours import bgr_to_rgb
from skyrescue.demo.predictor import cut_area, seen_area, to_tensor, view_area

CELL = 32  # one cell of the last layer stands for a step of 32 pixels
HEATMAP_STRENGTH = 0.45
DISPLAY_SIDE = 1000
BORDER_COLOUR = (255, 255, 255)
EXPLANATION = (
    "The heatmap shows which areas influenced this answer (red: most, blue: least). It is not an "
    "exact outline and no proof that the answer is right. A white border marks the part the model "
    "saw; without a border it saw the whole photo."
)


def compute_heatmap(
    model: nn.Module, small: Image.Image, view: str, class_index: int
) -> np.ndarray:
    """Return a value from 0 to 1 for every pixel the model saw.

    The last block gives 512 small maps, each reacting to some pattern. The
    gradient says how much each map pushes the score of the class up. We add the
    maps with these weights and keep only what speaks for the class.
    """
    saved = {}

    def keep_maps(module, inputs, output):
        saved["maps"] = output.detach()
        output.register_hook(lambda gradient: saved.update(gradient=gradient))

    hook = model.layer4[-1].register_forward_hook(keep_maps)
    try:
        with torch.enable_grad():
            score = model(to_tensor(small, view))[0, class_index]
            model.zero_grad()
            score.backward()
    finally:
        hook.remove()  # otherwise every photo would add one more hook
        model.zero_grad()

    weights = saved["gradient"][0].mean(dim=(1, 2), keepdim=True)
    cells = torch.relu((weights * saved["maps"][0]).sum(dim=0)).numpy()
    left, top, right, bottom = view_area(small.size, view)
    heatmap = stretch_cells(cells, right - left, bottom - top)
    return heatmap / max(float(heatmap.max()), 1e-12)


def stretch_cells(cells: np.ndarray, width: int, height: int) -> np.ndarray:
    """Enlarge the cells to the size of the model input, each at its true position.

    With ResNet's padding, cell number i looks at the area around pixel 32 * i.
    A plain resize would move everything 16 pixels down and to the right.
    """
    pixel_to_cell = np.array([[1 / CELL, 0, 0], [0, 1 / CELL, 0]], dtype=np.float32)
    return cv2.warpAffine(
        cells,
        pixel_to_cell,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def for_display(photo: Image.Image) -> Image.Image:
    """Make a very large photo smaller, because the browser does not need all pixels."""
    copy = photo.copy()
    copy.thumbnail((DISPLAY_SIDE, DISPLAY_SIDE))
    return copy


def draw_heatmap(photo: Image.Image, heatmap: np.ndarray, view: str) -> Image.Image:
    """Lay the heatmap over exactly the area the model saw, and frame it if that is not all."""
    shown = for_display(photo)
    area = [
        round(value * shown.size[i % 2] / photo.size[i % 2])
        for i, value in enumerate(seen_area(photo.size, view))
    ]
    left, top, right, bottom = area
    # A very long photo can become so thin that the area would have no pixels.
    right, bottom = max(right, left + 1), max(bottom, top + 1)
    size = (right - left, bottom - top)
    stretched = cv2.resize(heatmap, size, interpolation=cv2.INTER_LINEAR)
    colours = bgr_to_rgb(cv2.applyColorMap(np.uint8(255 * stretched), cv2.COLORMAP_JET))
    part = shown.crop((left, top, right, bottom))
    shown.paste(Image.blend(part, Image.fromarray(colours), HEATMAP_STRENGTH), (left, top))
    if view == "center" or cut_area(photo.size) != (0, 0, *photo.size):
        ImageDraw.Draw(shown).rectangle(
            (left, top, right - 1, bottom - 1), outline=BORDER_COLOUR, width=3
        )
    return shown


def explain(
    model: nn.Module, photo: Image.Image, small: Image.Image, view: str, class_index: int
) -> Image.Image:
    """Return the photo with the heatmap for one class."""
    return draw_heatmap(photo, compute_heatmap(model, small, view, class_index), view)
