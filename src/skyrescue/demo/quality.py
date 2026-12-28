"""Warn about photos that are hard to judge: blurred, dark, pale or noisy.

Blur, darkness and low contrast only add a warning and never change the answer, because smoke, fog
and snow make a photo soft and pale by nature. Noise is the one exception: the model tends to call
noisy disasters normal, so a noisy photo is never called NORMAL (see "decide" in rules.py).
"""

import cv2
import numpy as np
from PIL import Image

LOW_PERCENTILE = 1  # 1 of 100 training photos is below the limit
NOISE_PERCENTILE = 99  # 1 of 100 training photos is above the limit
LOW_MESSAGES = {
    "sharpness": "The photo looks blurred.",
    "brightness": "The photo is very dark.",
    "contrast": "The photo has very little contrast.",
}
NOISE_MESSAGE = (
    "The photo is very noisy (grainy). Noise can hide a disaster, so this photo is never called "
    "NORMAL."
)
LIMIT_NAMES = {*LOW_MESSAGES, "noise"}
# Gives 0 on flat areas, smooth ramps and straight edges, so mostly noise is left.
NOISE_FILTER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)


def estimate_noise(grey: np.ndarray) -> float:
    """Estimate the standard deviation of the noise with Immerkaer's method (1996).

    The blur check cannot do this: noise looks like many tiny edges and makes a
    photo seem extra sharp. This filter ignores simple edges. The factor turns
    the average size of its answers into the standard deviation of the noise.
    Very fine texture, such as leaves, still counts as some noise.
    """
    answers = cv2.filter2D(grey, cv2.CV_64F, NOISE_FILTER)[1:-1, 1:-1]  # no neighbours outside
    return float(np.sqrt(np.pi / 2) / 6 * np.abs(answers).mean())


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
        "noise": estimate_noise(grey),
    }


def choose_limits(measurements: list[dict[str, float]]) -> dict[str, float]:
    """Call a photo unusual if almost all training photos are better."""
    limits = {
        name: float(np.percentile([item[name] for item in measurements], LOW_PERCENTILE))
        for name in LOW_MESSAGES
    }
    noise = [item["noise"] for item in measurements]
    limits["noise"] = float(np.percentile(noise, NOISE_PERCENTILE))
    return limits


def is_noisy(measured: dict[str, float], limits: dict[str, float]) -> bool:
    """Noise is the only measurement where a high value is bad."""
    return measured["noise"] > limits["noise"]


def quality_warnings(measured: dict[str, float], limits: dict[str, float]) -> list[str]:
    """Return a sentence for every measurement on the wrong side of its limit."""
    warnings = [text for name, text in LOW_MESSAGES.items() if measured[name] < limits[name]]
    return warnings + ([NOISE_MESSAGE] if is_noisy(measured, limits) else [])
