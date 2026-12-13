"""Evaluation metrics helpers."""
from __future__ import annotations

from typing import Any


def accuracy(labels, preds):
    labels = list(labels); preds = list(preds)
    if not labels:
        return 0.0
    return sum(1 for a, b in zip(labels, preds) if a == b) / len(labels)


def balanced_accuracy(labels, preds):
    labels = list(labels); preds = list(preds)
    classes = set(labels)
    recalls = []
    for c in classes:
        tot = sum(1 for a in labels if a == c)
        cor = sum(1 for a, b in zip(labels, preds) if a == c and b == c)
        recalls.append(cor / tot if tot else 0.0)
    return sum(recalls) / len(recalls) if recalls else 0.0


def pd_recall(labels, preds):
    labels = list(labels); preds = list(preds)
    tot = sum(1 for a in labels if a == "PD")
    cor = sum(1 for a, b in zip(labels, preds) if a == "PD" and b == "PD")
    return cor / tot if tot else 0.0


def f1(labels, preds):
    labels = list(labels); preds = list(preds)
    # PD as positive
    tp = sum(1 for a, b in zip(labels, preds) if a == "PD" and b == "PD")
    fp = sum(1 for a, b in zip(labels, preds) if a != "PD" and b == "PD")
    fn = sum(1 for a, b in zip(labels, preds) if a == "PD" and b != "PD")
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * p * r / (p + r) if (p + r) else 0.0


def confusion_matrix(labels, preds):
    classes = ["HEALTHY", "PD"]
    cm = {c: {c2: 0 for c2 in classes} for c in classes}
    for a, b in zip(labels, preds):
        cm[a][b] += 1
    return cm


def consistency(repeat_labels):
    """Fraction of cases where all repeats agree."""
    if not repeat_labels:
        return 0.0
    agree = 0
    for labels in repeat_labels:
        if len(set(labels)) == 1:
            agree += 1
    return agree / len(repeat_labels)


def hallucination_rate(reviews):
    """From Critic reviews; n/a if critic unavailable."""
    if not reviews:
        return None
    total = len(reviews)
    with_hall = sum(1 for r in reviews if r.get("hallucinations"))
    return with_hall / total
