"""The only place where the colour order changes.

OpenCV stores a pixel as blue, green, red (BGR). Pillow and our model use red, green, blue (RGB).
Mixing them up gives no error: a fire would just turn blue and the model would quietly fail.

So everything that comes out of OpenCV goes through this function at once, and everything after it
is RGB. Nothing has to be turned back: we draw with RGB colours, and the videos are written by
ffmpeg, which is told that it gets RGB.
"""

import cv2
import numpy as np


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Use this directly after OpenCV gives us a video frame or a coloured heatmap."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
