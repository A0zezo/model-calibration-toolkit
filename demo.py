"""Synthetic over-confident classifier: shows the gap between accuracy and calibration."""
import numpy as np

from calibration import (
    accuracy,
    brier,
    confusion_matrix,
    ece,
    expected_cost,
    mce,
    nll,
    per_class_report,
    reliability_bins,
)


def make_overconfident(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.25).astype(int)          # 25% positives
    # True probability, then a model that overstates confidence
    true_p = np.where(y == 1, rng.beta(6, 2, n), rng.beta(2, 6, n))
    # Push every probability away from 0.5: a confident model that is wrong often
    probs = np.clip(0.5 + (true_p - 0.5) * 1.8, 0.001, 0.999)
    return y, probs


def main():
    y, probs = make_overconfident()
    pred = (probs >= 0.5).astype(int)

    print(f"n={len(y)}  positives={y.sum()} ({y.mean():.1%})")
    print(f"accuracy      {accuracy(y, pred):.4f}")
    print(f"macro F1      {np.mean([r.f1 for r in per_class_report(y, pred)]):.4f}")
    print(f"Brier         {brier(y, probs):.4f}")
    print(f"NLL           {nll(y, probs):.4f}")
    print(f"ECE (10 bins) {ece(y, probs):.4f}")
    print(f"MCE (10 bins) {mce(y, probs):.4f}")

    m, labels = confusion_matrix(y, pred)
    print("\nconfusion matrix (rows=true, cols=pred), labels", labels)
    print(m)

    print("\nreliability (10 bins)")
    print(f"{'bin':>14} {'count':>6} {'mean_pred':>10} {'observed':>9} {'gap':>7}")
    for b in reliability_bins(y, probs):
        print(f"{b['bin']:>14} {b['count']:>6} {b['mean_pred']:>10.3f} {b['observed']:>9.3f} {b['mean_pred']-b['observed']:>7.3f}")

    print("\nthreshold sweep (fn cost 10, fp cost 1)")
    print(f"{'thr':>5} {'cost':>9} {'precision':>9} {'recall':>7}")
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        pred_t = (probs >= t).astype(int)
        tp = int(((y == 1) & (pred_t == 1)).sum())
        prec = tp / max(1, int(pred_t.sum()))
        rec = tp / max(1, int((y == 1).sum()))
        print(f"{t:>5.1f} {expected_cost(y, probs, t):>9.0f} {prec:>9.3f} {rec:>7.3f}")


if __name__ == "__main__":
    main()
