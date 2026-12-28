"""Tests for video mode and the page. The videos are generated and have a few tiny frames."""

import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest
from conftest import dummy_image
from PIL import Image

import skyrescue.demo
from skyrescue.data.common import CLASSES, DataError
from skyrescue.demo import video
from skyrescue.demo.app import KEY_FRAME_CLASS, PAGE_CSS, as_clock, build_app, show_video
from skyrescue.demo.events import PLEASE_CHECK
from skyrescue.demo.predictor import Prediction
from skyrescue.demo.rules import ALERT, NORMAL_STATUS, NOT_SURE
from skyrescue.demo.video import analyse_video, choose_samples, choose_times, read_frames


def make_video(path: Path, seconds: float, rate: float = 10, colour=None, size=(96, 64)) -> Path:
    """Write a small H.264 video. Colours are RGB."""
    writer = imageio_ffmpeg.write_frames(str(path), size, fps=rate, macro_block_size=2)
    writer.send(None)
    for number in range(round(seconds * rate)):
        photo = Image.new("RGB", size, colour) if colour else dummy_image(number).resize(size)
        writer.send(np.asarray(photo).copy())
    writer.close()
    return path


class FakePredictor:
    """Answers from a list instead of a model, but still looks like the real one."""

    def __init__(self, predictor, statuses):
        self.model, self.settings = predictor.model, predictor.settings
        self.real, self.statuses = predictor, list(statuses)

    def predict(self, photo):
        status = self.statuses.pop(0)
        top = CLASSES.index("normal" if status == NORMAL_STATUS else "fire")
        probabilities = np.full(5, 0.05)
        probabilities[top] = 0.8
        return Prediction(status, probabilities, [], False, self.real.predict(photo).small)


# --- colours --------------------------------------------------------------------------


@pytest.mark.parametrize("colour", [(230, 20, 20), (20, 20, 230)])
def test_photo_and_video_give_the_model_the_same_colours(predictor, tmp_path, colour, monkeypatch):
    """A strongly red and a strongly blue picture, as a photo and as a video."""
    seen = []
    real = predictor.predict_small
    monkeypatch.setattr(predictor, "predict_small", lambda small: seen.append(small) or real(small))
    predictor.predict(Image.new("RGB", (96, 64), colour))
    analyse_video(predictor, make_video(tmp_path / "a.mp4", 1, colour=colour), tmp_path / "b.mp4")
    photo, *frames = (np.asarray(small).mean(axis=(0, 1)) for small in seen)
    assert photo == pytest.approx(colour)
    assert len(frames) == 5
    for frame in frames:
        assert frame == pytest.approx(photo, abs=12)  # video compression changes colours a little


def test_annotated_video_keeps_the_colours(predictor, tmp_path):
    source = make_video(tmp_path / "a.mp4", 1, colour=(230, 20, 20))
    analyse_video(predictor, source, tmp_path / "b.mp4")
    _, frame = next(read_frames(tmp_path / "b.mp4", {0}))
    red, _, blue = np.asarray(frame)[-20:].mean(axis=(0, 1))
    assert red > 200 and blue < 60


def test_colour_order_is_changed_in_one_file_only():
    folder = Path(skyrescue.demo.__file__).parent
    files = [path.name for path in folder.glob("*.py") if "cvtColor" in path.read_text("utf-8")]
    assert files == ["colours.py"]


# --- times and samples ----------------------------------------------------------------


def test_one_sample_per_second():
    times = [index / 30 for index in range(300)]
    assert choose_samples(times) == list(range(0, 300, 30))


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (3, 3), (5, 5), (30, 5), (120, 5)])
def test_short_clips_are_sampled_faster(count, expected):
    assert len(choose_samples([index / 30 for index in range(count)])) == expected


def test_times_prefer_stamps_over_a_wrong_header():
    stamps = [0.5 + index / 10 for index in range(20)]
    times, note = choose_times(stamps, header_rate=1000)
    assert times[-1] == pytest.approx(1.9) and note == ""


@pytest.mark.parametrize("rate", [0, -1, float("nan"), 90000])
def test_missing_or_wrong_frame_rate(rate):
    times, note = choose_times([0.0] * 50, rate)
    assert times[25] == 1.0 and "assumed" in note
    assert choose_times([0.0] * 50, 10)[0][25] == 2.5


def test_uneven_frame_times_keep_their_length(tmp_path):
    source = make_video(tmp_path / "a.mp4", 1)
    times = [0, 0.1, 0.2, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6]
    pictures = list(video.steady_pictures(source, times, [], rate=10))
    assert len(pictures) == pytest.approx(10 * video.video_length(times), abs=1)


# --- whole videos ---------------------------------------------------------------------


def test_normal_length_video(predictor, tmp_path):
    fake = FakePredictor(predictor, [NORMAL_STATUS] * 2 + [ALERT] * 5 + [NORMAL_STATUS])
    result = analyse_video(fake, make_video(tmp_path / "a.mp4", 8), tmp_path / "b.mp4")
    assert len(result.frames) == 8
    [event] = result.events
    assert (event.status, event.class_name, event.start) == (ALERT, "fire", 2)
    assert len(result.key_frames) == 1
    info = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(result.annotated)],
        capture_output=True,
        text=True,
    ).stderr
    assert "h264" in info and "yuv420p" in info and "00:00:08.0" in info


@pytest.mark.parametrize(("statuses", "marked"), [("ok ok", False), ("ok ?", True)])
def test_clip_with_too_few_frames_still_shows_them(predictor, tmp_path, statuses, marked):
    kinds = {"ok": NORMAL_STATUS, "?": NOT_SURE}
    fake = FakePredictor(predictor, [kinds[word] for word in statuses.split()])
    source = make_video(tmp_path / "a.mp4", 0.2)
    text, events, gallery, _, frames, _ = show_video(fake, str(source), tmp_path / "work")
    assert len(frames) == 2
    assert "can never raise one" in text
    assert ("# PLEASE CHECK" in text) == marked
    assert len(events) == len(gallery) == int(marked)
    if marked:
        assert events[0][2] == PLEASE_CHECK


def test_scattered_alerts_are_mentioned(predictor, tmp_path):
    fake = FakePredictor(predictor, [ALERT, NORMAL_STATUS, NORMAL_STATUS, ALERT, NORMAL_STATUS])
    result = analyse_video(fake, make_video(tmp_path / "a.mp4", 1), tmp_path / "b.mp4")
    assert result.events == []
    assert any("2 of 5 checked frames" in note for note in result.notes)


def test_long_video_is_cut_and_says_so(predictor, tmp_path, monkeypatch):
    monkeypatch.setattr(video, "MAX_SECONDS", 6)
    result = analyse_video(predictor, make_video(tmp_path / "a.mp4", 9), tmp_path / "b.mp4")
    assert len(result.frames) == 6
    assert any("Only the first" in note for note in result.notes)


def test_broken_videos(predictor, tmp_path):
    garbage = tmp_path / "a.mp4"
    garbage.write_bytes(b"this is not a video" * 100)
    with pytest.raises(DataError, match="damaged"):
        analyse_video(predictor, garbage, tmp_path / "b.mp4")


def test_video_that_stops_early_says_so(predictor, tmp_path):
    whole = make_video(tmp_path / "a.avi", 8)
    data = whole.read_bytes()
    broken = tmp_path / "broken.avi"
    broken.write_bytes(data[: len(data) // 2])
    result = analyse_video(predictor, broken, tmp_path / "b.mp4")
    assert result.frames
    assert any("NOT checked" in note for note in result.notes)


def test_unreadable_frames_are_counted(predictor, tmp_path, monkeypatch):
    source = make_video(tmp_path / "a.mp4", 1)
    real = video.read_frames
    monkeypatch.setattr(
        video, "read_frames", lambda *args: (item for item in real(*args) if item[0] != 0)
    )
    result = analyse_video(predictor, source, tmp_path / "b.mp4")
    assert len(result.frames) == 4
    assert any("1 of 5 sampled frames" in note for note in result.notes)
    monkeypatch.setattr(video, "read_frames", lambda *args: iter(()))
    with pytest.raises(DataError, match="None of the sampled"):
        analyse_video(predictor, source, tmp_path / "b.mp4")


def test_rotated_phone_video_is_turned(tmp_path):
    source = make_video(tmp_path / "a.mp4", 1)
    turned = tmp_path / "turned.mp4"
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-display_rotation", "90", "-i", str(source)]
    subprocess.run([*command, "-c", "copy", str(turned)], check=True, capture_output=True)
    _, frame = next(read_frames(turned, {0}))
    assert frame.size == (64, 96)


def test_encoding_failure_keeps_events_and_key_frames(predictor, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("no ffmpeg")

    source = make_video(tmp_path / "a.mp4", 1)
    monkeypatch.setattr(imageio_ffmpeg, "write_frames", fail)
    result = analyse_video(FakePredictor(predictor, [ALERT] * 5), source, tmp_path / "b.mp4")
    assert result.annotated is None
    assert len(result.events) == len(result.key_frames) == 1
    assert any("could not be made" in note for note in result.notes)


def test_banner_fits_a_very_narrow_video():
    picture = video.draw_banner(Image.new("RGB", (64, 640)), "ALERT: collapsed building", video.RED)
    assert picture.shape[1] == 64 and picture.shape[0] > 640
    assert all(side % 2 == 0 for side in picture.shape[:2])


# --- the page -------------------------------------------------------------------------


def test_app_builds_without_starting_a_server(predictor, tmp_path):
    app = build_app(predictor, tmp_path)
    assert not app.is_running
    assert app.analytics_enabled is False
    assert app.delete_cache is not None
    assert "Not for real emergencies" in str(app.get_config_file())


def test_key_frames_use_the_css_that_shows_whole_pictures(predictor, tmp_path):
    """The look itself was checked in a browser. This notices if the two names drift apart."""
    parts = build_app(predictor, tmp_path).get_config_file()["components"]
    gallery = next(part for part in parts if part["type"] == "gallery")
    assert KEY_FRAME_CLASS in gallery["props"]["elem_classes"]
    assert f".{KEY_FRAME_CLASS} .thumbnail-lg" in PAGE_CSS


def test_clock():
    assert [as_clock(value) for value in (0, 9.96, 75.5)] == ["0:00.0", "0:10.0", "1:15.5"]
