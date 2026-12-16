# Skill Routing for TRFS Research

trfs-autoresearch orchestrates. Domain skills execute. Read a skill's `SKILL.md` before using it for
the first time in a project.

Skills are referenced by name. The first five ship in this repository. The rest are from the
Orchestra Research AI Research Skills set; if one is not installed, do the work directly with the
library it names.

## Core skills (this repository)

| Task | Skill | Notes |
|---|---|---|
| Load-time checks on decays, IRF alignment, background subtraction, normalization | `trfs-signal-analysis` | Never rewrite the user's loader; wrap it |
| Laguerre deconvolution, average lifetime, Laguerre-coefficient features | `trfs-signal-analysis` | `scripts/laguerre.py` |
| Grouped CV harness, patient-level aggregation, patient bootstrap CIs | `trfs-signal-analysis` | `scripts/grouped_eval.py`; use for every experiment |
| Raw-decay classification: MiniRocket, MultiRocket, Arsenal, HIVE-COTE 2, InceptionTime | `aeon` | Input shape `(n_cases, n_channels, n_timepoints)`; spectral channels map to aeon channels |
| Feature-based models: logistic regression, SVM, random forest, gradient boosting | `scikit-learn` | Always inside a `Pipeline` with grouped CV |
| Calibration, threshold selection, class imbalance | `scikit-learn` | Thresholds chosen inside the training folds only |
| Paired comparison of models across folds, CIs, effect sizes, multiple-comparison correction | `statistical-analysis` | Sampling unit is the patient, not the decay |

## Supporting skills (Orchestra set)

| Task | Skill |
|---|---|
| Custom PyTorch 1D-CNN, ResNet or transformer on decays | `ml-training-recipes` |
| Training loop structure, checkpointing | `pytorch-lightning` |
| Experiment tracking | `weights-and-biases`, `mlflow`, `tensorboard` or `swanlab` (match the project) |
| Publication figures | `academic-plotting` |
| New hypotheses when stuck | `brainstorming-research-ideas`, `creative-thinking-for-research` |
| Paper draft (only after the user asks) | `ml-paper-writing` |
| Conference slides | `presenting-conference-talks` |

## Do not route to

LLM pretraining, fine-tuning, RLHF, quantization, serving, RAG, agent frameworks, tokenizers and
mechanistic-interpretability skills. They do not apply to TRFS decay data.

## Decision guide

- **Small dataset (under about 100 patients):** prefer physics features with regularized linear
  models, and MiniRocket. Treat deep models as exploratory; they rarely beat these at this size.
- **Multiple spectral channels:** test per-channel features and multichannel aeon models. Channel
  ratios often carry most of the signal.
- **Point-wise labels within a patient** (for example, margin mapping): still group folds by patient;
  report point-wise and patient-level metrics.
- **Variable IRF between sessions:** prioritize per-measurement IRF deconvolution, or give the IRF to
  the model as an extra input channel.
