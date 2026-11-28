"""Confusion matrix, per-class metrics, and probability calibration metrics.

Everything is plain numpy: no sklearn needed for the metrics themselves, so the
math is readable and you can check it by hand.

Calibration metrics implemented:
  * reliability bins  - bin by predicted probability, compare to observed rate
  * ECE               - expected calibration error (bin-size weighted gap)
  * MCE               - maximum calibration error
  * Brier score       - mean squared error of the probabilities
  * NLL               - mean negative log likelihood (log loss)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _check(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    if y_true.size == 0:
        raise ValueError("empty input")
    return y_true, y_pred


def confusion_matrix(y_true, y_pred, labels: list | None = None) -> tuple[np.ndarray, list]:
    y_true, y_pred = _check(y_true, y_pred)
    labels = list(labels) if labels is not None else sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    index = {lab: i for i, lab in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[index[t], index[p]] += 1
    return m, labels


@dataclass
class ClassReport:
    label: object
    support: int
    precision: float
    recall: float
    f1: float


def per_class_report(y_true, y_pred, labels: list | None = None) -> list[ClassReport]:
    m, labels = confusion_matrix(y_true, y_pred, labels)
    out = []
    for i, lab in enumerate(labels):
        tp = m[i, i]
        fp = m[:, i].sum() - tp
        fn = m[i, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out.append(ClassReport(lab, int(m[i, :].sum()), precision, recall, f1))
    return out


def macro_f1(y_true, y_pred, labels: list | None = None) -> float:
    return float(np.mean([r.f1 for r in per_class_report(y_true, y_pred, labels)]))


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = _check(y_true, y_pred)
    return float((y_true == y_pred).mean())


def reliability_bins(y_true, probs, n_bins: int = 10) -> list[dict]:
    y_true, probs = _check(y_true, probs)
    if probs.min() < 0 or probs.max() > 1:
        raise ValueError("probabilities must be in [0, 1]")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs > lo) & (probs <= hi) if lo > 0 else (probs >= lo) & (probs <= hi)
        if not mask.any():
            continue
        out.append(
            {
                "bin": f"({lo:.2f}, {hi:.2f}]",
                "count": int(mask.sum()),
                "mean_pred": float(probs[mask].mean()),
                "observed": float(y_true[mask].mean()),
            }
        )
    return out


def ece(y_true, probs, n_bins: int = 10) -> float:
    y_true, probs = _check(y_true, probs)
    bins = reliability_bins(y_true, probs, n_bins)
    n = len(y_true)
    return float(sum(b["count"] / n * abs(b["mean_pred"] - b["observed"]) for b in bins))


def mce(y_true, probs, n_bins: int = 10) -> float:
    bins = reliability_bins(y_true, probs, n_bins)
    return float(max(abs(b["mean_pred"] - b["observed"]) for b in bins))


def brier(y_true, probs) -> float:
    y_true, probs = _check(y_true, probs)
    return float(np.mean((probs - y_true) ** 2))


def nll(y_true, probs, eps: float = 1e-12) -> float:
    y_true, probs = _check(y_true, probs)
    p = np.clip(probs, eps, 1 - eps)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def expected_cost(y_true, probs, threshold: float, fn_cost: float = 10.0, fp_cost: float = 1.0) -> float:
    """Business cost of a fixed threshold: missed positives are usually the expensive error."""
    y_true, probs = _check(y_true, probs)
    pred = (probs >= threshold).astype(int)
    fn = int(((y_true == 1) & (pred == 0)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    return float(fn * fn_cost + fp * fp_cost)
