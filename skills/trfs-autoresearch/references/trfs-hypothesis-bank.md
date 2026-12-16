# TRFS Hypothesis Bank

Starting hypotheses for improving a TRFS classification technique. Adapt them to the project; drop
those that do not apply. Each states a mechanism, so a result teaches something whether it is
positive or negative.

## A. Signal conditioning and deconvolution

- **A1 IRF handling.** Using the IRF measured in the same session (or per measurement), instead of
  one global IRF, improves the metric because IRF drift between sessions shifts apparent lifetimes.
- **A2 Laguerre order and alpha.** Tuning the Laguerre order L and scale alpha (inside the training
  folds) improves fit residuals and the metric, because a poor basis under- or over-fits the decay
  tail.
- **A3 Constrained deconvolution.** Enforcing a non-negative, monotonically decreasing decay reduces
  noise-driven variance in lifetime features, especially at low SNR.
- **A4 Background and baseline.** Subtracting the pre-pulse baseline per measurement removes an
  offset that biases long-lifetime estimates.
- **A5 Time alignment.** Aligning decays to the IRF peak (sub-bin, by cross-correlation) reduces
  jitter that blurs features.
- **A6 SNR gating.** Excluding or down-weighting low-SNR decays (training folds only; report how many
  are excluded per class) removes label noise. Check this does not change class balance unfairly.

## B. Features

- **B1 Average lifetime per channel** (intensity-weighted) as the minimal physics baseline.
- **B2 Laguerre coefficients** as features, normalized per decay.
- **B3 Spectral intensity ratios** between channels (for example collagen vs NADH vs FAD bands);
  ratios cancel probe-coupling and distance effects that raw intensities carry.
- **B4 Multi-exponential parameters** (tau1, tau2, amplitude fraction) from a constrained fit.
- **B5 Phasor coordinates** (g, s) per channel at the laser repetition frequency or its harmonics.
- **B6 Spatial context.** For scanned or margin data, neighborhood statistics of features add context
  that single points lack. Keep neighbors from the same patient within the same fold.

## C. Models

- **C1 Regularized logistic regression on B1 to B3** as a strong, interpretable baseline.
- **C2 Gradient boosting on engineered features**, for nonlinear interactions between channels.
- **C3 MiniRocket or MultiRocket on raw, aligned decays** with channels stacked; fast and often
  strong on small data.
- **C4 Raw decay plus IRF as an extra input channel**, so the model learns the deconvolution.
- **C5 InceptionTime or a 1D-CNN** (exploratory below about 100 patients).
- **C6 Ensembles** of a physics-feature model and a raw-decay model; they make different errors.

## D. Data and evaluation

- **D1 Augmentation:** Poisson noise at the measured photon counts, small time shifts, IRF jitter,
  gain scaling. Applied to training folds only.
- **D2 Class imbalance:** class weights or balanced sampling, with thresholds tuned inside the folds.
- **D3 Patient-level aggregation:** mean probability vs majority vote vs a trimmed mean over a
  patient's measurements.
- **D4 Calibration:** probabilities calibrated inside the folds; report the Brier score with the
  main metric.
- **D5 Confound removal:** if session, probe or intensity predicts the label, test normalization or
  stratification that removes it, and report the metric with and without it.

## E. Proposed acquisition changes (proposal only; never claim results)

Record in `findings.md` with the evidence that motivates them:
- spectral band changes suggested by which channels carry the signal
- longer integration or more averaging where low SNR limits accuracy
- more frequent IRF measurement if IRF drift matters
- probe-contact or distance control if intensity confounds appear
