"""Turn true and predicted classes into the numbers we report."""

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from skyrescue.data.common import CLASSES

NORMAL = CLASSES.index("normal")
FLOOD = CLASSES.index("flood")
HEADLINE_METRICS = ["macro_f1", "mean_recall", "flood_recall", "false_alarm_rate"]


def count_confusion(true: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Count every combination. Rows are the true class, columns the predicted class."""
    return confusion_matrix(true, predicted, labels=range(len(CLASSES)))


def compute_metrics(true: np.ndarray, predicted: np.ndarray) -> dict:
    """Compute the headline metrics and the numbers per class.

    Accuracy is left out on purpose: always saying "normal" already scores about
    68% there. Macro-F1 counts all five classes equally. If a class is never
    predicted, its precision is undefined and counted as 0.
    """
    true, predicted = np.asarray(true), np.asarray(predicted)
    precision, recall, f1, images = precision_recall_fscore_support(
        true, predicted, labels=range(len(CLASSES)), average=None, zero_division=0
    )
    return {
        "macro_f1": float(f1.mean()),
        "mean_recall": float(recall.mean()),
        "flood_recall": float(recall[FLOOD]),
        # Normal photos that were called any kind of disaster.
        "false_alarm_rate": float((predicted[true == NORMAL] != NORMAL).mean()),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "images": int(images[index]),
            }
            for index, name in enumerate(CLASSES)
        },
    }


def always_normal(true: np.ndarray) -> dict:
    """Score a "model" that never looks at the photo. A real model must clearly beat it."""
    return compute_metrics(true, np.full(len(true), NORMAL))
