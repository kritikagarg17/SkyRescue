"""Tests for calibration, thresholds, quality and the 4-of-5 rule. Hand-made numbers only."""

import numpy as np
import pandas as pd
import pytest
from conftest import dummy_image
from PIL import Image, ImageFilter

from skyrescue.data.common import CLASSES
from skyrescue.demo.calibrate import choose_view, cross_fit, make_folds
from skyrescue.demo.events import PLEASE_CHECK, UNCLEAR, FrameResult, find_events
from skyrescue.demo.predictor import Prediction, make_small
from skyrescue.demo.quality import (
    NOISE_MESSAGE,
    choose_limits,
    estimate_noise,
    is_noisy,
    measure_quality,
    quality_warnings,
)
from skyrescue.demo.robustness import damage
from skyrescue.demo.rules import (
    ALERT,
    NORMAL_STATUS,
    NOT_SURE,
    calibration_error,
    choose_t_alert,
    choose_t_normal,
    decide,
    decide_plainly,
    fit_temperature,
    log_loss,
    measure_rule,
    to_probabilities,
)

FIRE, FLOOD, NORMAL = (CLASSES.index(name) for name in ("fire", "flood", "normal"))


def clean(values: np.ndarray) -> np.ndarray:
    """No photo is noisy."""
    return np.zeros(len(values), dtype=bool)


def row(top: int, confidence: float) -> list[float]:
    """Probabilities with a chosen top class; the rest is shared equally."""
    values = [(1 - confidence) / 4] * 5
    values[top] = confidence
    return values


# --- calibration ----------------------------------------------------------------------


def overconfident_logits() -> tuple[np.ndarray, np.ndarray]:
    """Very large scores, although every fifth answer is wrong."""
    rng = np.random.default_rng(0)
    true = rng.integers(0, 5, 300)
    shown = np.where(np.arange(300) % 5 == 0, (true + 1) % 5, true)
    logits = rng.normal(size=(300, 5))
    logits[np.arange(300), shown] += 12
    return logits, true


def test_temperature_never_changes_the_top_class():
    logits, _ = overconfident_logits()
    for temperature in (0.1, 0.7, 1, 3, 10):
        probabilities = to_probabilities(logits, temperature)
        assert (probabilities.argmax(axis=1) == logits.argmax(axis=1)).all()
        assert probabilities.sum(axis=1) == pytest.approx(1)


def test_temperature_repairs_an_overconfident_model():
    logits, true = overconfident_logits()
    temperature = fit_temperature(logits, true)
    assert temperature > 1
    assert log_loss(logits, true, temperature) < log_loss(logits, true)
    after = calibration_error(to_probabilities(logits, temperature), true)
    assert after < calibration_error(to_probabilities(logits), true)


def test_calibration_error_by_hand():
    """Two photos at 80%, one of them right: 80% promised, 50% delivered."""
    probabilities = np.array([row(FIRE, 0.8), row(FIRE, 0.8)])
    assert calibration_error(probabilities, np.array([FIRE, FLOOD])) == pytest.approx(0.3)


# --- thresholds -----------------------------------------------------------------------


def test_decide_by_hand():
    probabilities = np.array(
        [row(FIRE, 0.80), row(FIRE, 0.79), row(NORMAL, 0.90), row(NORMAL, 0.89)]
    )
    status = decide(probabilities, 0.80, 0.90, clean(probabilities))
    assert status.tolist() == [
        ALERT,
        NOT_SURE,
        NORMAL_STATUS,
        NOT_SURE,
    ]


def test_t_alert_is_the_smallest_value_with_enough_correct_alerts():
    probabilities = np.array([row(FIRE, 0.605)] + [row(FIRE, 0.9)] * 19)
    true = np.array([FLOOD] + [FIRE] * 19)
    assert choose_t_alert(probabilities, true) == (0.50, True)  # 19 of 20 is exactly 95%
    true[1] = FLOOD
    assert choose_t_alert(probabilities, true) == (0.95, False)
    true[1] = FIRE
    fewer = np.arange(20) != 19  # 18 of 19 is too few, so the wrong one at 0.605 must go
    assert choose_t_alert(probabilities[fewer], true[fewer]) == (0.61, True)


def test_t_normal_when_both_limits_hold():
    """100 normal photos at 0.95 and one of 50 disasters called normal at 0.70 and at 0.65."""
    probabilities = np.array(
        [row(NORMAL, 0.95)] * 100 + [row(NORMAL, 0.705), row(NORMAL, 0.655)] + [row(FIRE, 0.9)] * 48
    )
    true = np.array([NORMAL] * 100 + [FIRE] * 50)
    # 1 of 50 is exactly 2%, so it is enough that the photo at 0.655 is caught.
    assert choose_t_normal(probabilities, true, 0.5, clean(true)) == (0.66, True, True)


def test_t_normal_respects_the_not_sure_limit_when_both_cannot_hold():
    normal = [row(NORMAL, 0.65)] * 20 + [row(NORMAL, 0.95)] * 80
    missed = [row(NORMAL, 0.605)] * 2 + [row(NORMAL, 0.90)] * 3
    probabilities = np.array(normal + missed + [row(FIRE, 0.9)] * 45)
    true = np.array([NORMAL] * 100 + [FIRE] * 50)
    threshold, missed_ok, not_sure_ok = choose_t_normal(probabilities, true, 0.5, clean(true))
    # Above 0.65, 20% of the normal photos would be NOT SURE. 0.61 catches what it can.
    assert (threshold, missed_ok, not_sure_ok) == (0.61, False, True)
    status = decide(probabilities, 0.5, threshold, clean(true))
    assert (status[:100] == NOT_SURE).mean() <= 0.10


def test_t_normal_says_so_when_even_the_lowest_value_is_too_strict():
    probabilities = np.array([row(NORMAL, 0.4)] * 10 + [row(FIRE, 0.9)] * 10)
    true = np.array([NORMAL] * 10 + [FIRE] * 10)
    assert choose_t_normal(probabilities, true, 0.5, clean(true)) == (0.50, True, False)


def test_measure_rule_by_hand():
    true = np.array([FIRE, FIRE, FIRE, FIRE, NORMAL, NORMAL])
    probabilities = np.array(
        [row(FIRE, 0.9), row(FLOOD, 0.9), row(NORMAL, 0.9), row(NORMAL, 0.5)]
        + [row(FIRE, 0.9), row(NORMAL, 0.9)]
    )
    predicted = probabilities.argmax(axis=1)
    result = measure_rule(true, predicted, decide(probabilities, 0.8, 0.8, clean(true)))
    assert (result["missed_count"], result["disasters"]) == (1, 4)
    for key in ("missed", "disaster_not_sure", "wrong_type"):
        assert result[key] == 0.25
    assert result["false_alarm"] == 0.5
    assert result["not_sure"] == pytest.approx(1 / 6)
    assert result["per_class"]["fire"]["right"] == 0.25
    plain = measure_rule(true, predicted, decide_plainly(probabilities))
    assert plain["missed"] == 0.5
    assert plain["not_sure"] == 0


def test_view_choice():
    assert choose_view({"center": 0.95, "whole": 0.945}) == "whole"
    assert choose_view({"center": 0.95, "whole": 0.93}) == "center"


def test_cross_fitting_never_shares_a_group():
    rows = pd.DataFrame(
        {
            "class": np.repeat(CLASSES, 30),
            "group_id": [f"g{number // 3}" for number in range(150)],
        }
    )
    measured = []
    for fit_rows, held_out in make_folds(rows):
        assert not set(rows["group_id"][fit_rows]) & set(rows["group_id"][held_out])
        measured += held_out.tolist()
    assert sorted(measured) == list(range(150))


# --- quality --------------------------------------------------------------------------


def test_quality_warnings_for_blurred_and_dark_photos():
    sharp = Image.fromarray(np.random.default_rng(1).integers(0, 256, (300, 300, 3), np.uint8))
    small = make_small(sharp)
    limits = {name: value * 0.8 for name, value in measure_quality(small).items()}
    limits["noise"] = 1000  # this test is about the other three
    assert quality_warnings(measure_quality(small), limits) == []
    blurred = make_small(sharp.filter(ImageFilter.GaussianBlur(5)))
    assert "The photo looks blurred." in quality_warnings(measure_quality(blurred), limits)
    dark = make_small(sharp.point(lambda value: value // 5))
    assert "The photo is very dark." in quality_warnings(measure_quality(dark), limits)
    flat = Image.new("RGB", (256, 256), "white")
    assert "The photo has very little contrast." in quality_warnings(measure_quality(flat), limits)


def test_quality_limits_are_the_first_percentile():
    names = ("sharpness", "brightness", "contrast", "noise")
    measured = [dict.fromkeys(names, n) for n in range(101)]
    assert choose_limits(measured) == {
        "sharpness": 1,
        "brightness": 1,
        "contrast": 1,
        "noise": 99,
    }


def test_noise_estimate_finds_the_real_strength():
    """Grey noise of a known strength on a flat and on a smooth picture."""
    noise = np.random.default_rng(0).normal(0, 12, (256, 256))
    ramp = np.linspace(60, 190, 256) * np.ones((256, 1))
    for picture in (np.full((256, 256), 128.0), ramp):
        assert estimate_noise(np.uint8(picture)) < 1
        assert estimate_noise(np.uint8(picture + noise)) == pytest.approx(12, rel=0.05)


def grainy_photo(seed: int, strength: float = 4) -> Image.Image:
    """Real photos always have a little texture; the plain dummy images have none."""
    pixels = np.asarray(make_small(dummy_image(seed)))
    grain = np.random.default_rng(seed).normal(0, strength, pixels.shape)
    return Image.fromarray(np.clip(pixels + grain, 0, 255).astype(np.uint8))


def test_only_a_noisy_photo_exceeds_the_noise_limit():
    limits = choose_limits([measure_quality(grainy_photo(n)) for n in range(20)])
    small = grainy_photo(50, strength=3)
    clean_photo, blurred, noisy = (
        measure_quality(damage(small, condition, 1)) for condition in ("clean", "blur", "noise")
    )
    assert not is_noisy(clean_photo, limits) and not is_noisy(blurred, limits)
    assert is_noisy(noisy, limits)
    assert NOISE_MESSAGE in quality_warnings(noisy, limits)
    # The reason for this check: noise looks extra sharp to the blur check.
    assert noisy["sharpness"] > clean_photo["sharpness"]


# --- the noise rule -------------------------------------------------------------------


def test_noise_turns_normal_into_not_sure_and_keeps_alert():
    probabilities = np.array([row(NORMAL, 0.99), row(FIRE, 0.99), row(FIRE, 0.5)])
    noisy = np.ones(3, dtype=bool)
    assert decide(probabilities, 0.8, 0.8, noisy).tolist() == [NOT_SURE, ALERT, NOT_SURE]
    assert decide(probabilities, 0.8, 0.8, ~noisy).tolist() == [NORMAL_STATUS, ALERT, NOT_SURE]


def test_noise_check_is_part_of_the_choice_of_t_normal():
    """A missed disaster that the noise check catches needs no higher threshold."""
    probabilities = np.array([row(NORMAL, 0.95)] * 100 + [row(NORMAL, 0.8)] * 5)
    probabilities = np.vstack([probabilities, [row(FIRE, 0.9)] * 45])
    true = np.array([NORMAL] * 100 + [FIRE] * 50)
    noisy = np.zeros(150, dtype=bool)
    assert choose_t_normal(probabilities, true, 0.5, noisy) == (0.81, True, True)
    noisy[100:105] = True
    assert choose_t_normal(probabilities, true, 0.5, noisy) == (0.50, True, True)
    noisy[:11] = True  # 11% of the normal photos: the 10% limit counts these too
    assert choose_t_normal(probabilities, true, 0.5, noisy) == (0.50, True, False)


def test_cross_fitting_applies_the_noise_check_and_counts_it():
    true = np.repeat(np.arange(5), 20)
    logits = np.eye(5)[true] * 8
    logits[0] = np.eye(5)[NORMAL] * 8  # one disaster that looks normal
    rows = pd.DataFrame(
        {"class": np.array(CLASSES)[true], "group_id": [f"g{n}" for n in range(100)]}
    )
    noisy = np.zeros(100, dtype=bool)
    before = cross_fit(logits, true, noisy, rows)
    assert before["moved"].tolist() == [0, 0]
    assert before["measured"]["missed_count"] == 1
    noisy[[0, 1, -1]] = True  # the hidden disaster, a clear disaster and a normal photo
    after = cross_fit(logits, true, noisy, rows)
    assert after["moved"].tolist() == [1, 1]
    assert after["measured"]["missed_count"] == 0
    assert after["measured"]["normal_not_sure"] == 1 / 20


# --- the 4-of-5 rule ------------------------------------------------------------------


def make_frames(text: str) -> list[FrameResult]:
    """One letter per second: F fire alert, L flood alert, ? not sure, . normal."""
    kinds = {
        "F": (ALERT, FIRE, 0.9),
        "L": (ALERT, FLOOD, 0.9),
        "?": (NOT_SURE, FIRE, 0.5),
        ".": (NORMAL_STATUS, NORMAL, 0.95),
    }
    frames = []
    for second, letter in enumerate(text):
        status, top, confidence = kinds[letter]
        probabilities = np.array(row(top, confidence + second / 1000))
        prediction = Prediction(status, probabilities, [], False, dummy_image(0))
        frames.append(FrameResult(second, float(second), prediction))
    return frames


def spans(text: str) -> list[tuple]:
    events = find_events(make_frames(text), float(len(text)))
    return [(item.status, item.class_name, item.start, item.end) for item in events]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("........", []),
        ("FFF.....", []),
        ("..FFFF..", [(ALERT, "fire", 2, 7)]),  # at 7 only 3 of the last 5 are fire
        (".F.FFF.F", [(ALERT, "fire", 1, 8)]),  # two overlapping alerts are one event
        ("FFFF", [(ALERT, "fire", 0, 4)]),
        ("FFLLFFLL", [(PLEASE_CHECK, UNCLEAR, 0, 8)]),  # the classes do not agree
        ("..????..", [(PLEASE_CHECK, UNCLEAR, 2, 7)]),
        ("FFFF....FFFF", [(ALERT, "fire", 0, 5), (ALERT, "fire", 8, 12)]),
        ("??FFFF..", [(PLEASE_CHECK, UNCLEAR, 0, 2), (ALERT, "fire", 2, 7)]),
        ("FFF?F?FFF", [(ALERT, "fire", 0, 9)]),  # the "please check" at 5 is replaced
        ("FFFF??", [(ALERT, "fire", 0, 5), (PLEASE_CHECK, UNCLEAR, 5, 6)]),
    ],
)
def test_events_by_hand(text, expected):
    assert spans(text) == expected


def test_event_remembers_the_most_confident_agreeing_frame():
    event = find_events(make_frames("FFFF...."), 8.0)[0]
    assert event.best.index == 3


@pytest.mark.parametrize("text", ["F", "?", ".F", "..?", "FFF"])
def test_short_clip_with_any_suspicious_frame_is_marked(text):
    """It can never raise an alert, but a possible disaster must stay visible."""
    assert spans(text) == [(PLEASE_CHECK, UNCLEAR, 0, len(text))]


def test_short_clip_without_suspicious_frames_has_no_event():
    assert spans("...") == []
