"""Turn the answers for single video frames into events, with the 4-of-5 rule.

One wrong frame should not raise an alarm, and one missed frame should not end it.
"""

from collections import Counter
from dataclasses import dataclass

from skyrescue.demo.predictor import Prediction
from skyrescue.demo.rules import ALERT, NORMAL_STATUS

WINDOW = 5
NEEDED = 4
PLEASE_CHECK = "PLEASE CHECK"
UNCLEAR = "unclear"


@dataclass
class FrameResult:
    """The answer for one sampled frame."""

    index: int  # position in the video file
    time: float  # seconds
    prediction: Prediction


@dataclass
class Event:
    """A stretch of the video that a person should look at."""

    start: float
    end: float
    status: str
    class_name: str
    best: FrameResult  # the agreeing frame with the highest confidence


def agrees(result: FrameResult, status: str, class_name: str) -> bool:
    """Say whether one frame supports an event of this kind."""
    if status == ALERT:
        return result.prediction.status == ALERT and result.prediction.class_name == class_name
    return result.prediction.status != NORMAL_STATUS


def judge_window(window: list[FrameResult]) -> tuple[str, str] | None:
    """Return (status, class) if at least 4 of the last 5 frames agree, otherwise None."""
    alerts = Counter(
        item.prediction.class_name for item in window if item.prediction.status == ALERT
    )
    for class_name, count in alerts.items():
        if count >= NEEDED:
            return ALERT, class_name
    if sum(agrees(item, PLEASE_CHECK, UNCLEAR) for item in window) >= NEEDED:
        return PLEASE_CHECK, UNCLEAR
    return None


def make_event(
    results: list[FrameResult], kind: tuple[str, str], start: float, end: float
) -> Event:
    """Collect the agreeing frames of a time range and remember the most confident one."""
    members = [item for item in results if start <= item.time < end and agrees(item, *kind)]
    best = max(members, key=lambda item: item.prediction.confidence)
    return Event(start, end, *kind, best)


def find_events(results: list[FrameResult], video_end: float) -> list[Event]:
    """Find all events in the sampled frames.

    An event starts at the first agreeing frame of the window that triggered it
    and ends at the first frame where 4 of 5 is no longer true. If a "please
    check" turns into an alert, the alert takes over from its own start.
    video_end must be later than the last frame.
    """
    if len(results) < NEEDED:
        return check_short_clip(results, video_end)
    spans = []  # each is [kind, start, end]
    current = None
    for position, result in enumerate(results):
        window = results[max(0, position - WINDOW + 1) : position + 1]
        kind = judge_window(window)
        if kind == current:
            continue
        if current is not None:
            spans[-1][2] = result.time
        if kind is not None:
            start = next(item.time for item in window if agrees(item, *kind))
            add_span(spans, kind, start, video_end)
        current = kind
    return [make_event(results, *span) for span in spans]


def add_span(spans: list[list], kind: tuple[str, str], start: float, video_end: float) -> None:
    """Add an event without letting two events cover the same moment.

    The first agreeing frame lies in the past, so a new event can reach back into
    the last one. An alert then replaces a "please check". If both are of the
    same kind they are one event with a short doubt in the middle.
    """
    if kind[0] == ALERT:
        while spans and spans[-1][0][0] == PLEASE_CHECK and spans[-1][1] >= start:
            spans.pop()
        if spans and spans[-1][0][0] == PLEASE_CHECK:
            spans[-1][2] = min(spans[-1][2], start)
    if spans and spans[-1][0] == kind and start <= spans[-1][2]:
        spans[-1][2] = video_end
        return
    if spans:
        start = max(start, spans[-1][2])
    spans.append([kind, start, video_end])


def check_short_clip(results: list[FrameResult], video_end: float) -> list[Event]:
    """Mark a clip that is too short for the 4-of-5 rule if any frame looks suspicious.

    It can never raise an alert, but a possible disaster must not be hidden
    only because the clip is short.
    """
    kind = (PLEASE_CHECK, UNCLEAR)
    if not any(agrees(item, *kind) for item in results):
        return []
    return [make_event(results, kind, 0.0, video_end)]
