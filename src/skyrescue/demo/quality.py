"""Warn about photos that are hard to judge: blurred, dark or with little contrast.

This only adds a warning and never changes the class, because smoke, fog and snow make a photo
soft and pale by nature.
"""

import cv2
import numpy as np
from PIL import Image

LIMIT_PERCENTILE = 1  # 1 of 100 training photos is below the limit
MESSAGES = {
    "sharpness": "The photo looks blurred.",
    "brightness": "The photo is very dark.",
    "contrast": "The photo has very little contrast.",
}


def measure_quality(small: Image.Image) -> dict[str, float]:
    """Measure the photo after it was made small, so a large photo is not judged differently.

    The Laplacian reacts to edges. A sharp photo has strong edges next to calm
    areas, so its values spread widely. In a blurred photo they are all near 0.
    """
    grey = np.asarray(small.convert("L"))
    return {
        "sharpness": float(cv2.Laplacian(grey, cv2.CV_64F).var()),
        "brightness": float(grey.mean()),
        "contrast": float(grey.std()),
    }


def choose_limits(measurements: list[dict[str, float]]) -> dict[str, float]:
    """Call a photo unusual if it is below almost all training photos."""
    return {
        name: float(np.percentile([item[name] for item in measurements], LIMIT_PERCENTILE))
        for name in MESSAGES
    }


def quality_warnings(small: Image.Image, limits: dict[str, float]) -> list[str]:
    """Return a sentence for every measurement below its limit."""
    measured = measure_quality(small)
    return [text for name, text in MESSAGES.items() if measured[name] < limits[name]]
