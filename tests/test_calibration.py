import numpy as np
import pytest

from calibration import (
    accuracy,
    brier,
    confusion_matrix,
    ece,
    expected_cost,
    macro_f1,
    mce,
    nll,
    per_class_report,
    reliability_bins,
)


def test_confusion_matrix_and_metrics():
    y = [1, 1, 0, 0, 1, 0]
    p = [1, 0, 0, 0, 1, 1]
    m, labels = confusion_matrix(y, p)
    assert labels == [0, 1]
    assert m.tolist() == [[2, 1], [1, 2]]
    assert accuracy(y, p) == pytest.approx(4 / 6)
    rep = {r.label: r for r in per_class_report(y, p)}
    assert rep[1].precision == pytest.approx(2 / 3)
    assert rep[1].recall == pytest.approx(2 / 3)
    assert macro_f1(y, p) == pytest.approx(2 / 3)


def test_perfect_predictions():
    y = [0, 1, 1, 0]
    assert accuracy(y, y) == 1.0
    assert macro_f1(y, y) == 1.0


def test_brier_and_nll_reference_values():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.6, 0.4])
    assert brier(y, p) == pytest.approx(np.mean([0.01, 0.01, 0.16, 0.16]))
    expected = -np.mean(np.log([0.9, 0.9, 0.6, 0.6]))
    assert nll(y, p) == pytest.approx(expected)


def test_ece_zero_when_perfectly_calibrated():
    # In each bin the observed rate equals the predicted probability exactly.
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    p = np.array([0.5] * 8)
    assert ece(y, p) == pytest.approx(0.0)
    assert mce(y, p) == pytest.approx(0.0)


def test_ece_detects_overconfidence():
    y = np.zeros(100, dtype=int)
    p = np.full(100, 0.9)
    assert ece(y, p) == pytest.approx(0.9)
    assert mce(y, p) == pytest.approx(0.9)


def test_bins_cover_all_rows():
    y = np.array([1, 0] * 50)
    p = np.linspace(0, 1, 100)
    bins = reliability_bins(y, p)
    assert sum(b["count"] for b in bins) == 100
    assert all(0.0 <= b["observed"] <= 1.0 for b in bins)


def test_expected_cost_prefers_catching_positives():
    y = np.array([1, 0, 0, 0])
    p = np.array([0.6, 0.55, 0.1, 0.05])
    assert expected_cost(y, p, 0.5) == pytest.approx(1.0)   # one false positive
    assert expected_cost(y, p, 0.9) == pytest.approx(10.0)  # one false negative


def test_bad_input():
    with pytest.raises(ValueError):
        accuracy([1, 0], [1])
    with pytest.raises(ValueError):
        accuracy([], [])
    with pytest.raises(ValueError):
        reliability_bins([1, 0], [1.2, 0.4])
