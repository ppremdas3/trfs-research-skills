---
name: trfs-signal-analysis
description: Processes and evaluates time-resolved fluorescence spectroscopy (TRFS) and fluorescence-lifetime decay data - IRF handling, baseline subtraction, alignment, Laguerre deconvolution, average lifetime and Laguerre-coefficient features, spectral intensity ratios, and patient-grouped cross-validation with patient-level metrics and bootstrap confidence intervals. Use when working with fluorescence decays (pulse sampling, TCSPC or gated), building features or classifiers from them, or comparing TRFS models without patient leakage.
license: MIT
metadata:
  version: "1.0.0"
  scripts: "scripts/laguerre.py, scripts/grouped_eval.py (tested in tests/test_scripts.py)"
---

# TRFS Signal Analysis

Procedures and tested code for turning fluorescence decays into reliable features and for
evaluating TRFS classifiers without patient leakage.

## Requirements

```bash
pip install numpy scipy scikit-learn   # pytest to run tests/
```

The scripts are plain modules. Copy `scripts/laguerre.py` and `scripts/grouped_eval.py` into the
project's `src/` (or add the folder to `sys.path`), then import them. Run `python -m pytest tests/`
in this skill folder to check them in a new environment.

## Data conventions

- Decays: array `(n, K)` for one channel or `(n, C, K)` for C spectral channels, K time bins.
  This is also aeon's collection format, so the same array goes to aeon classifiers unchanged.
- Bin width `dt_ns` is constant and known. Record it; lifetimes are in ns only if it is right.
- IRF: `(K,)` global, `(C, K)` per channel, or the same shape as the decays for per-measurement IRFs.
- Metadata table (one row per decay): `group_id` (patient or specimen), `label`, plus nuisance
  variables (session, probe, operator, site, acquisition time). Keep these for confound checks.

## Step 1: Inspect before processing

For a few decays per class and session, plot raw decay, IRF and log-scale decay. Check:
- **Baseline:** the pre-pulse region should be flat. A nonzero offset biases long-lifetime estimates.
- **Saturation or clipping:** flat tops at the digitizer limit. Exclude or flag them.
- **SNR:** peak counts or peak-to-noise ratio per decay. Keep it as a column; low SNR drives
  lifetime noise and can confound labels.
- **Timing jitter:** peak position relative to the IRF peak, across sessions.
- **IRF drift:** overlay IRFs from different sessions. Visible drift means per-session IRF matters.

Report these numbers per class. If SNR or peak timing differ by class, a model can learn them
instead of the tissue: treat that as a confound.

## Step 2: Condition the decays

Apply in this order. Every step that learns a parameter from data is fit on training folds only.

1. **Baseline subtraction** per decay: subtract the mean of the pre-pulse bins.
2. **Alignment** (optional): shift each decay so its rising edge aligns with the IRF. Use
   cross-correlation with sub-bin interpolation. Keep the shift as a feature for confound checks.
3. **Windowing:** keep a fixed window starting a little before the rise and long enough for the
   slowest decay to fall to a few percent. Use the same window for decays and IRF.
4. **Do not normalize away intensity before deconvolution.** Compute intensity features first, then
   normalize for shape-only features.

## Step 3: Laguerre deconvolution and lifetime features

`scripts/laguerre.py` implements Laguerre-expansion deconvolution (details and choices in
[references/laguerre-deconvolution.md](references/laguerre-deconvolution.md)).

```python
from laguerre import laguerre_deconvolve, laguerre_features, select_alpha, LaguerreFeatures

fit = laguerre_deconvolve(decay, irf, dt_ns=0.08, order=12, constrained=True)
fit.tau_avg_ns, fit.nmse, fit.h          # lifetime, fit quality, intrinsic decay

alpha, _ = select_alpha(X_train, irf, dt_ns=0.08, order=12)     # training data only
f = laguerre_features(X, irf, dt_ns=0.08, order=12, alpha=alpha)
# f["tau_avg_ns"] (n, C), f["intensity"] (n, C), f["intensity_ratio"] (n, C),
# f["coef"] (n, C, order) shape-only coefficients, f["nmse"] (n, C)
```

Inside a sklearn `Pipeline`, use `LaguerreFeatures(irf=..., dt_ns=..., tune_alpha=True)` so alpha is
chosen within each training fold.

Quality gate: inspect the NMSE distribution per class and session. High NMSE means the order or
alpha does not fit, the IRF is wrong, or the decay is corrupted. Do not let a model learn from fit
failures.

## Step 4: Feature sets to compare

| Set | Contents | Why |
|---|---|---|
| F1 physics minimal | average lifetime per channel | Interpretable baseline |
| F2 plus ratios | F1 plus intensity ratio per channel | Ratios cancel probe coupling and distance |
| F3 plus shape | F2 plus normalized Laguerre coefficients | Captures multi-exponential shape |
| F4 raw | aligned, baseline-subtracted decays (n, C, K) | For aeon / deep models |
| F5 raw plus IRF | F4 with the IRF stacked as extra channels | Lets the model learn deconvolution |

Optional: multi-exponential fit parameters, and phasor coordinates (g, s) per channel. These are
not implemented in the scripts.

Absolute intensities depend on probe contact, distance and gain. Prefer ratios unless the system is
calibrated, and test whether absolute intensity predicts acquisition session.

## Step 5: Evaluate with patient grouping

Use `scripts/grouped_eval.py` for every experiment, so all results share folds, seeds and
aggregation. The full protocol is in
[references/evaluation-protocol.md](references/evaluation-protocol.md).

```python
from grouped_eval import evaluate, compare, auc_from_proba
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

make = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
base = evaluate(make, F1, y, groups, n_splits=5, seeds=(0, 1, 2))
cand = evaluate(make, F2, y, groups, n_splits=5, seeds=(0, 1, 2))
print(cand["summary"])          # fold mean/SD, pooled group score with patient-bootstrap CI
print(compare(base, cand))      # paired fold deltas, Wilcoxon p, bootstrap CI of the difference
```

`evaluate` raises an error if any patient appears in both train and validation folds. Pass
`metric=auc_from_proba` for AUC. Aggregation options: `"mean"`, `"median"`, `"trimmed"`, `"vote"`.

## Step 6: Confound check

For each nuisance variable (session, probe, operator, site, SNR, alignment shift), run `evaluate`
with that variable alone as the feature (one-hot or numeric), using the same folds. If it predicts
the label nearly as well as the model, the model may be learning acquisition, not tissue. Report it
and test mitigations: per-session normalization, per-session IRF, or stratifying folds by session.

## Common mistakes

- Splitting by decay instead of by patient. Inflates accuracy, often by a lot.
- Choosing alpha, order, thresholds, feature selection or scalers on all data before CV.
- Reporting decay-level accuracy as the headline when labels are per patient.
- Using one global IRF when the IRF drifts between sessions.
- Treating an improvement smaller than the fold SD as real.
- Excluding low-SNR decays without reporting how many were excluded per class.
- Touching the held-out test set during development.
