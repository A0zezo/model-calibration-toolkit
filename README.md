# model-calibration-toolkit

Confusion matrix, per-class precision/recall/F1, and the calibration metrics that tell you
whether a model's probabilities mean anything: reliability bins, ECE, MCE, Brier, NLL, plus a
cost-weighted threshold sweep.

Pure numpy, no scikit-learn dependency for the metrics, so the arithmetic is short enough to check.

```
pip install -r requirements.txt
python demo.py
python -m pytest -q      # 8 passed in 0.05s
```

## Why calibration

A classifier can be accurate and still be useless for decisions: if it says 0.9 and is right 35%
of the time, any threshold you set from those numbers is wrong. Accuracy and F1 do not see this,
ECE does. The demo below is a model with 93.8% accuracy whose mid-range probabilities are off by
up to 26 points.

## Real output (`python demo.py`)

```
n=4000  positives=1014 (25.4%)
accuracy      0.9380
macro F1      0.9211
Brier         0.0523
NLL           0.1797
ECE (10 bins) 0.0666
MCE (10 bins) 0.2662

confusion matrix (rows=true, cols=pred), labels [0, 1]
[[2801  185]
 [  63  951]]

reliability (10 bins)
           bin  count  mean_pred  observed     gap
  (0.00, 0.10]   1848      0.011     0.002   0.009
  (0.10, 0.20]    350      0.147     0.014   0.133
  (0.20, 0.30]    315      0.247     0.025   0.222
  (0.30, 0.40]    184      0.347     0.092   0.255
  (0.40, 0.50]    167      0.446     0.180   0.266
  (0.50, 0.60]    125      0.547     0.352   0.195
  (0.60, 0.70]    139      0.644     0.612   0.033
  (0.70, 0.80]     94      0.749     0.734   0.015
  (0.80, 0.90]    132      0.848     0.902  -0.054
  (0.90, 1.00]    646      0.987     0.981   0.006

threshold sweep (fn cost 10, fp cost 1)
  thr      cost precision  recall
  0.3       649     0.671   0.984
  0.4       652     0.753   0.967
  0.5       815     0.837   0.938
  0.6      1174     0.897   0.894
  0.7      1970     0.943   0.811
  0.8      2635     0.968   0.743
```

What to look at:

- `ECE 0.0666` against `accuracy 0.9380`: the model looks good on accuracy but its probabilities
  are stretched away from 0.5, so in the 0.30-0.50 band it claims 35-45% and delivers 9-18%.
- The confusion matrix shows the imbalance is handled decently (63 false negatives vs 951 true
  positives) but 185 false positives is the price.
- The threshold sweep with `fn_cost=10, fp_cost=1` bottoms out at 0.3 (cost 649) rather than at the
  default 0.5 (cost 815). Accuracy-optimal and cost-optimal are not the same threshold.

## API

`confusion_matrix`, `per_class_report`, `macro_f1`, `accuracy`, `reliability_bins`, `ece`, `mce`,
`brier`, `nll`, `expected_cost`.

## Limits

- Binary calibration only (`reliability_bins` / `ece` / `mce` / `brier` / `nll` expect `y_true` in
  {0,1} and probabilities). The confusion matrix and per-class report are multiclass.
- Fixed-width bins. With few samples per bin ECE is noisy; 10 bins needs a few thousand rows.
- No recalibration fitting (Platt/isotonic) is included, only measurement.

## Files

| file | purpose |
| --- | --- |
| `calibration.py` | all metrics |
| `demo.py` | synthetic over-confident classifier printed above |
| `tests/test_calibration.py` | hand-checked reference values, edge cases |
