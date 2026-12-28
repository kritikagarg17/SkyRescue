"""Read a video, judge about one frame per second, and write an annotated copy."""

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
from PIL import Image

from skyrescue.data.common import CLASSES, DataError
from skyrescue.demo.colours import bgr_to_rgb
from skyrescue.demo.events import NEEDED, Event, FrameResult, find_events
from skyrescue.demo.gradcam import explain
from skyrescue.demo.predictor import Predictor
from skyrescue.demo.rules import ALERT, NORMAL_STATUS

MAX_SECONDS = 180
SHORT_CLIP_SECONDS = 5
MIN_SAMPLES = 5
# Rates outside this range are mistakes in the file, for example 0 or 1000 frames per second.
MIN_RATE, MAX_RATE = 0.2, 240
FALLBACK_RATE = 25.0
FAILED_READS = 10  # give up after this many failures in a row: it is the end of the file
OUTPUT_SIDE = 1280
OUTPUT_RATE = 30
# Banner colours in RGB, like everything after the reader.
RED, AMBER, GREY = (190, 30, 30), (180, 110, 0), (70, 70, 70)


@dataclass
class VideoResult:
    """Everything the video tab shows."""

    frames: list[FrameResult]
    events: list[Event]
    notes: list[str]
    key_frames: list[Image.Image] = field(default_factory=list)  # one per event
    annotated: Path | None = None


# --- 1. Read --------------------------------------------------------------------------


def open_video(path: Path) -> cv2.VideoCapture:
    """Open a video that turns phone recordings the right way up by itself."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise DataError("This file could not be opened as a video. It may be damaged.")
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return capture


def is_plausible(rate: float) -> bool:
    return math.isfinite(rate) and MIN_RATE <= rate <= MAX_RATE


def choose_times(stamps: list[float], header_rate: float) -> tuple[list[float], str]:
    """Return the time of every frame in seconds, and a note if we had to guess.

    The time stamp of each frame is the best source, because it stays right even
    if the frame rate in the file header is wrong. If the stamps make no sense we
    use the header, and if that makes no sense either we assume 25 per second.
    """
    if len(stamps) > 1:
        steps = np.diff(stamps)
        length = stamps[-1] - stamps[0]
        if (steps > 0).all() and is_plausible(len(steps) / length):
            return [stamp - stamps[0] for stamp in stamps], ""
    if is_plausible(header_rate):
        return [index / header_rate for index in range(len(stamps))], ""
    note = (
        f"The file has no usable frame rate. {FALLBACK_RATE:.0f} frames per second were assumed, "
        "so all times may be wrong."
    )
    return [index / FALLBACK_RATE for index in range(len(stamps))], note


def read_times(path: Path) -> tuple[list[float], list[str]]:
    """Go through the video once to learn when each frame is shown.

    The frame count and length in the header are often wrong, so we count ourselves.
    """
    capture = open_video(path)
    try:
        header_rate = capture.get(cv2.CAP_PROP_FPS)
        header_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        guessed_rate = header_rate if is_plausible(header_rate) else FALLBACK_RATE
        stamps = []
        too_long = False
        while grab_next(capture):
            stamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            seconds = stamp - stamps[0] if stamps and stamp > 0 else len(stamps) / guessed_rate
            if seconds >= MAX_SECONDS or len(stamps) >= MAX_SECONDS * MAX_RATE:
                too_long = True
                break
            stamps.append(stamp)
    finally:
        capture.release()
    if not stamps:
        raise DataError("No frame of this video could be read. It may be damaged.")

    times, note = choose_times(stamps, header_rate)
    notes = [note] if note else []
    if times[-1] >= MAX_SECONDS:  # the guess while reading was too low
        too_long = True
        times = [time for time in times if time < MAX_SECONDS]
    if too_long:
        notes.append(
            f"The video is longer than {MAX_SECONDS // 60} minutes. Only the first "
            f"{MAX_SECONDS // 60} minutes were checked."
        )
    elif math.isfinite(header_count) and len(stamps) < 0.9 * header_count:
        notes.append(
            f"Only {len(stamps)} of about {header_count:.0f} frames could be read. The rest of "
            "the video may be damaged and was NOT checked."
        )
    return times, notes


def grab_next(capture: cv2.VideoCapture) -> bool:
    """Move to the next frame, skipping a few unreadable ones."""
    return any(capture.grab() for _ in range(FAILED_READS))


def read_frames(path: Path, wanted: set[int]) -> Iterator[tuple[int, Image.Image]]:
    """Give the wanted frames as RGB photos. Frames that cannot be decoded are left out.

    This is the only place where video frames enter the program, so it is the
    only place where their colours are turned from BGR to RGB.
    """
    capture = open_video(path)
    try:
        for index in range(max(wanted, default=-1) + 1):
            if not grab_next(capture):
                return
            if index in wanted:
                readable, frame = capture.retrieve()
                if readable and frame is not None and frame.size:
                    yield index, Image.fromarray(bgr_to_rgb(frame))
    finally:
        capture.release()


# --- 2. Sample ------------------------------------------------------------------------


def video_length(times: list[float]) -> float:
    """Add the time that the last frame stays on screen."""
    step = times[-1] / (len(times) - 1) if len(times) > 1 else 1 / FALLBACK_RATE
    return times[-1] + step


def choose_samples(times: list[float]) -> list[int]:
    """Pick one frame per second, or at least five spread over a short clip."""
    if video_length(times) >= SHORT_CLIP_SECONDS:
        seconds = np.arange(0, times[-1] + 1e-6)
        # The small tolerance stops a time such as 0.9999 from being skipped.
        samples = np.searchsorted(np.array(times) + 1e-3, seconds)
        samples = np.unique(np.minimum(samples, len(times) - 1))
        if len(samples) >= MIN_SAMPLES:
            return samples.tolist()
    count = min(MIN_SAMPLES, len(times))
    return np.unique(np.linspace(0, len(times) - 1, count).round().astype(int)).tolist()


# --- 3. Write -------------------------------------------------------------------------


def frame_table(frames: list[FrameResult]) -> pd.DataFrame:
    """List every sampled frame, for the table on screen and for the CSV download."""
    rows = []
    for item in frames:
        result = item.prediction
        rows.append(
            {
                "time_seconds": round(item.time, 2),
                "frame": item.index,
                "status": result.status,
                "class": result.class_name,
                "confidence": round(result.confidence, 4),
                "second_class": CLASSES[result.ranking[1]],
                **{
                    f"prob_{name}": round(float(value), 4)
                    for name, value in zip(CLASSES, result.probabilities, strict=True)
                },
                "quality_warnings": " ".join(result.warnings),
            }
        )
    return pd.DataFrame(rows)


def banner_for(time: float, events: list[Event]) -> tuple[str, tuple[int, int, int]]:
    """Return the text and colour for one moment. No event is not the same as "safe"."""
    for event in events:
        if event.start <= time < event.end:
            if event.status == ALERT:
                return f"ALERT: {event.class_name.replace('_', ' ')}", RED
            return "PLEASE CHECK", AMBER
    return "No alert", GREY


def draw_banner(photo: Image.Image, text: str, colour: tuple[int, int, int]) -> np.ndarray:
    """Add a coloured bar above the picture, so nothing of the picture is covered."""
    width, height = photo.size
    bar = max(24, 2 * (height // 20))
    canvas = np.full((height + bar, width, 3), colour, dtype=np.uint8)
    canvas[bar:] = np.asarray(photo)
    text = f"{text} | Learning project"
    font, thickness = cv2.FONT_HERSHEY_SIMPLEX, max(1, bar // 20)
    text_width = cv2.getTextSize(text, font, 1.0, thickness)[0][0]
    scale = min(bar / 45, 0.95 * width / text_width)
    place = (int(0.02 * width), int(0.7 * bar))
    cv2.putText(canvas, text, place, font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return canvas


def output_size(size: tuple[int, int]) -> tuple[int, int]:
    """Limit the size, and make both sides even because H.264 needs that."""
    scale = min(1.0, OUTPUT_SIDE / max(size))
    width, height = (max(2, 2 * round(side * scale / 2)) for side in size)
    return width, height


def steady_pictures(
    source: Path, times: list[float], events: list[Event], rate: float
) -> Iterator[np.ndarray]:
    """Give pictures with a banner at a steady rate, as a video file needs them.

    Each moment shows the newest input frame, so a video with uneven frame times
    keeps its speed, and a frame that cannot be read is replaced by the one before.
    """
    total = max(1, round(video_length(times) * rate))
    written = 0
    picture = None
    for index, photo in read_frames(source, set(range(len(times)))):
        # The tiny number stops rounding from showing the old frame once too often.
        while picture is not None and written < min(total, times[index] * rate - 1e-6):
            yield picture
            written += 1
        text, colour = banner_for(times[index], events)
        picture = draw_banner(photo.resize(output_size(photo.size)), text, colour)
    while picture is not None and written < total:
        yield picture
        written += 1


def write_annotated(source: Path, target: Path, times: list[float], events: list[Event]) -> None:
    """Write an H.264 copy with a banner, which every browser can play."""
    rate = min(OUTPUT_RATE, max(1.0, len(times) / video_length(times)))
    writer = None
    try:
        for picture in steady_pictures(source, times, events, rate):
            if writer is None:
                writer = start_writer(target, (picture.shape[1], picture.shape[0]), rate)
            writer.send(picture)
    finally:
        if writer is not None:
            writer.close()  # also waits until ffmpeg has finished the file
    if not target.is_file() or target.stat().st_size == 0:
        raise OSError("ffmpeg wrote no video")


def start_writer(target: Path, size: tuple[int, int], rate: float):
    """Start the ffmpeg that comes with imageio-ffmpeg. OpenCV's own build has no H.264."""
    writer = imageio_ffmpeg.write_frames(
        str(target),
        size,
        pix_fmt_in="rgb24",
        fps=rate,
        codec="libx264",
        macro_block_size=2,
        # faststart lets a browser play the video before all of it has arrived.
        output_params=["-preset", "veryfast", "-movflags", "+faststart"],
    )
    writer.send(None)
    return writer


# --- 4. All steps ---------------------------------------------------------------------


def judge_frames(predictor: Predictor, path: Path, times: list[float]) -> list[FrameResult]:
    """Judge the sampled frames with the same predictor as single photos."""
    samples = set(choose_samples(times))
    return [
        FrameResult(index, times[index], predictor.predict(photo))
        for index, photo in read_frames(path, samples)
    ]


def draw_key_frames(predictor: Predictor, path: Path, events: list[Event]) -> list[Image.Image]:
    """Draw the heatmap on the most confident frame of every event.

    These frames are read again, so that a long video does not have to stay in memory.
    """
    best = {event.best.index for event in events}
    photos = dict(read_frames(path, best))
    pictures = []
    for event in events:
        result = event.best.prediction
        view = predictor.settings["view"]
        photo = photos[event.best.index]
        pictures.append(explain(predictor.model, photo, result.small, view, result.ranking[0]))
    return pictures


def summary_notes(frames: list[FrameResult], events: list[Event], sampled: int) -> list[str]:
    """Say what the events alone would hide."""
    notes = []
    if len(frames) < sampled:
        notes.append(f"{sampled - len(frames)} of {sampled} sampled frames could not be read.")
    if len(frames) < NEEDED:
        notes.append(
            f"Only {len(frames)} frame(s) could be checked. A video alert needs {NEEDED}, so this "
            "clip can never raise one. Look at the result of every frame below."
        )
    suspicious = sum(item.prediction.status != NORMAL_STATUS for item in frames)
    if suspicious and not events:
        notes.append(
            f"{suspicious} of {len(frames)} checked frames were ALERT or NOT SURE, but never "
            f"{NEEDED} of 5 in a row of samples. See the table of frames."
        )
    return notes


def analyse_video(predictor: Predictor, path: Path, target: Path) -> VideoResult:
    """Run everything. If only the annotated video fails, the other results are still returned."""
    times, notes = read_times(path)
    frames = judge_frames(predictor, path, times)
    if not frames:
        raise DataError("None of the sampled frames could be read. The video may be damaged.")
    events = find_events(frames, video_length(times))
    notes += summary_notes(frames, events, sampled=len(choose_samples(times)))
    result = VideoResult(frames, events, notes, draw_key_frames(predictor, path, events))
    try:
        write_annotated(path, target, times, events)
        result.annotated = target
    except Exception as error:  # ffmpeg can fail in many ways; none may hide a disaster
        print(f"WARNING: no annotated video: {type(error).__name__}: {error}")
        result.notes.append(
            "The annotated video could not be made. The events and key frames are complete."
        )
    return result
