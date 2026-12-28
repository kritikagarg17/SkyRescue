"""Turn the model's raw scores into honest probabilities and then into a decision.

A missed disaster is worse than a false alarm, but false alarms also cost trust. So there are
three answers: ALERT, NORMAL and NOT SURE.
"""

import numpy as np

from skyrescue.data.common import CLASSES
from skyrescue.train.metrics import NORMAL

ALERT = "ALERT"
NORMAL_STATUS = "NORMAL"
NOT_SURE = "NOT SURE"

ALERT_PRECISION = 0.95  # at least this share of alerts must name the correct class
MAX_MISSED = 0.02  # at most this share of disasters may be called NORMAL
MAX_NORMAL_NOT_SURE = 0.10  # at most this share of normal photos may become NOT SURE
# Whole percents, so that no step such as 0.57 suffers from adding up 0.01 many times.
ALERT_STEPS = [percent / 100 for percent in range(50, 96)]
NORMAL_STEPS = [percent / 100 for percent in range(50, 100)]
TEMPERATURES = np.geomspace(0.1, 10, 2001)  # each step is about 0.2% larger than the last
ECE_BINS = 10


# --- 1. Calibration -------------------------------------------------------------------


def log_probabilities(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Do the softmax in logs, because very small probabilities would be rounded to 0."""
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    return scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))


def to_probabilities(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Turn logits into probabilities. A temperature above 1 makes the model less sure.

    All five logits are divided by the same number, so their order never changes.
    """
    return np.exp(log_probabilities(logits, temperature))


def log_loss(logits: np.ndarray, true: np.ndarray, temperature: float = 1.0) -> float:
    """Average penalty for the probability given to the true class. Being sure and wrong hurts."""
    return float(-log_probabilities(logits, temperature)[np.arange(len(true)), true].mean())


def fit_temperature(logits: np.ndarray, true: np.ndarray) -> float:
    """Try many temperatures and keep the one with the lowest log loss.

    One number is enough, so a simple list is easier to explain than an optimizer.
    """
    return float(min(TEMPERATURES, key=lambda value: log_loss(logits, true, value)))


def calibration_error(probabilities: np.ndarray, true: np.ndarray) -> float:
    """Expected calibration error: how far confidence and reality are apart.

    Photos are sorted into ten bins by confidence. If the photos in the 90% bin
    are right only 80% of the time, that bin is off by 10 points. The result is
    the average over the bins, weighted by their number of photos.
    """
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == true
    bins = np.minimum((confidence * ECE_BINS).astype(int), ECE_BINS - 1)
    error = 0.0
    for number in range(ECE_BINS):
        inside = bins == number
        if inside.any():
            error += inside.mean() * abs(confidence[inside].mean() - correct[inside].mean())
    return float(error)


# --- 2. The decision ------------------------------------------------------------------


def decide(
    probabilities: np.ndarray, t_alert: float, t_normal: float, noisy: np.ndarray
) -> np.ndarray:
    """Give every row one status. Anything that is not clear enough becomes NOT SURE.

    noisy says for every row if the photo is above the noise limit. Such a photo
    is never called NORMAL, because noise makes the model overlook disasters. An
    ALERT stays: the model did see something, and hiding it would be worse.
    """
    top = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    status = np.full(len(probabilities), NOT_SURE, dtype=object)
    status[(top != NORMAL) & (confidence >= t_alert)] = ALERT
    status[(top == NORMAL) & (confidence >= t_normal) & ~noisy] = NORMAL_STATUS
    return status


def decide_plainly(probabilities: np.ndarray) -> np.ndarray:
    """Always believe the top class. This is what our rule is compared with."""
    return np.where(probabilities.argmax(axis=1) == NORMAL, NORMAL_STATUS, ALERT).astype(object)


# --- 3. Choosing the thresholds -------------------------------------------------------


def choose_t_alert(probabilities: np.ndarray, true: np.ndarray) -> tuple[float, bool]:
    """Return the smallest threshold with enough correct alerts, and whether one was found.

    The smallest, because every step up sends more real disasters to NOT SURE.
    """
    top = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    for threshold in ALERT_STEPS:
        alerts = (top != NORMAL) & (confidence >= threshold)
        if alerts.any() and (top == true)[alerts].mean() >= ALERT_PRECISION:
            return threshold, True
    return ALERT_STEPS[-1], False


def choose_t_normal(
    probabilities: np.ndarray, true: np.ndarray, t_alert: float, noisy: np.ndarray
) -> tuple[float, bool, bool]:
    """Return the threshold, and whether the missed limit and the NOT SURE limit are met.

    A higher threshold misses fewer disasters but makes more normal photos NOT
    SURE. If both limits cannot hold, the NOT SURE limit wins and we get as
    close to the missed limit as it allows.
    """
    options = []
    for threshold in NORMAL_STEPS:
        status = decide(probabilities, t_alert, threshold, noisy)
        missed = (status[true != NORMAL] == NORMAL_STATUS).mean()
        not_sure = (status[true == NORMAL] == NOT_SURE).mean()
        options.append((threshold, missed, not_sure))
    allowed = [option for option in options if option[2] <= MAX_NORMAL_NOT_SURE]
    if not allowed:  # even the lowest threshold is too strict, so take that one
        threshold, missed, _ = options[0]
        return threshold, bool(missed <= MAX_MISSED), False
    for threshold, missed, _ in allowed:
        if missed <= MAX_MISSED:
            return threshold, True, True
    # min() returns the first of equal options, which is the smallest threshold.
    threshold, _, _ = min(allowed, key=lambda option: option[1])
    return threshold, False, True


def fit_rule(logits: np.ndarray, true: np.ndarray, noisy: np.ndarray) -> dict:
    """Fit the temperature first, because the thresholds are applied to calibrated values."""
    temperature = fit_temperature(logits, true)
    probabilities = to_probabilities(logits, temperature)
    t_alert, alert_ok = choose_t_alert(probabilities, true)
    t_normal, missed_ok, not_sure_ok = choose_t_normal(probabilities, true, t_alert, noisy)
    return {
        "temperature": temperature,
        "t_alert": t_alert,
        "t_normal": t_normal,
        "alert_limit_met": alert_ok,
        "missed_limit_met": missed_ok,
        "not_sure_limit_met": not_sure_ok,
    }


# --- 4. Measuring a rule --------------------------------------------------------------


def share(selected: np.ndarray) -> float:
    """Share of True values, and "no number" instead of a crash if there are no photos."""
    return float(selected.mean()) if len(selected) else float("nan")


def measure_rule(true: np.ndarray, predicted: np.ndarray, status: np.ndarray) -> dict:
    """Count what the user of the demo would experience."""
    disaster = true != NORMAL
    alert, not_sure, missed = (status == name for name in (ALERT, NOT_SURE, NORMAL_STATUS))
    return {
        "missed": share(missed[disaster]),
        "missed_count": int(missed[disaster].sum()),
        "disasters": int(disaster.sum()),
        "disaster_not_sure": share(not_sure[disaster]),
        "wrong_type": share((alert & (predicted != true))[disaster]),
        "false_alarm": share(alert[~disaster]),
        "normal_not_sure": share(not_sure[~disaster]),
        "not_sure": share(not_sure),
        "alert_precision": share((predicted == true)[alert]),
        "per_class": {
            name: {
                "photos": int((true == index).sum()),
                "right": share(
                    (~not_sure & (predicted == true))[true == index],
                ),
                "wrong_alert": share((alert & (predicted != true))[true == index]),
                "called_normal": share(missed[true == index]),
                "not_sure": share(not_sure[true == index]),
            }
            for index, name in enumerate(CLASSES)
        },
    }
