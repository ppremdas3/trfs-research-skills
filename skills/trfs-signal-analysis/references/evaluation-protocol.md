# Evaluation Protocol for TRFS Classifiers

## Sets

- **Development set:** everything except the held-out test patients. All model building, tuning,
  feature and hyperparameter choices, and comparisons happen here with grouped CV.
- **Held-out test set:** a fixed list of patients, chosen before development. Scored once, at the
  end, with the frozen pipeline. Never used for any decision.

## Cross-validation

- `StratifiedGroupKFold(n_splits=5, shuffle=True)` with `groups = patient_id` (or specimen_id).
  Stratify on the patient's label when labels are per patient.
- Repeat over 3 seeds when the dataset has fewer than about 100 patients; fold-to-fold variance is
  large at that size.
- Everything that learns from data goes inside the fold: scaling, PCA, feature selection, Laguerre
  alpha and order, SNR thresholds, class weights, decision thresholds, calibration. Use a sklearn
  `Pipeline` or a `make_model` factory so it is refit per fold.
- Nested CV for hyperparameter search: inner `StratifiedGroupKFold` on the training fold only.

## Metrics

- Headline: the metric agreed at intake, computed at patient level when labels are per patient.
  Balanced accuracy for imbalanced classes; AUC when ranking matters.
- Also report: decay-level metric, sensitivity and specificity (or per-class recall), Brier score if
  probabilities are used clinically, and the confusion matrix at patient level.
- For multi-class problems, report macro-averaged metrics and per-class results.

## Uncertainty and comparison

- Per-fold mean and SD over all seed-fold pairs.
- Patient-bootstrap 95% CI of the pooled out-of-fold patient-level metric (resample patients, not
  decays).
- Paired comparison of two pipelines on identical folds: per-fold deltas, Wilcoxon signed-rank p,
  and a patient-bootstrap CI of the pooled difference. Folds share training data, so the p-value is
  approximate. Treat a CI that excludes 0 together with a consistent fold-wise sign as evidence.
- When comparing many variants, correct for multiplicity (Holm) or confirm the winner on fresh
  seeds before claiming it.
- An improvement smaller than the baseline's fold SD is not a finding.

## Patient-level aggregation

Options in `grouped_eval.aggregate_by_group`: mean probability (default), median, 10% trimmed mean,
and vote fraction. Aggregation is a modelling choice: compare the options as one hypothesis and
fix the choice before final testing. If some patients have mixed labels (for example, tumor and
healthy sites), evaluate at site level and report patient-level results separately; `evaluate`
reports how many groups have mixed labels.

## Reporting checklist

- Number of patients and decays per class, in development and test sets
- CV scheme, seeds, aggregation, and what was fit inside folds
- Headline metric: mean ± fold SD, and pooled value with patient-bootstrap CI
- Paired comparison with the baseline
- Exclusions (for example low SNR) per class
- Confound analysis results
- Test-set result, computed once, with its CI
