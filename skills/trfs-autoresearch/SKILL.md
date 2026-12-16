---
name: trfs-autoresearch
description: Runs a bounded, autonomous research loop to improve a time-resolved fluorescence spectroscopy (TRFS) analysis or classification technique, such as tissue or lesion classification from fluorescence decays. Use when the user already has a working TRFS data loader, a patient- or specimen-level split, a baseline model and one target metric, and wants an agent to iterate on deconvolution, features, models and evaluation while protecting the held-out test set. Routes work to trfs-signal-analysis, aeon, scikit-learn, statistical-analysis and the ML training and tracking skills.
version: 1.0.0
license: MIT
metadata:
  derived-from: "autoresearch 1.0.0 by Orchestra Research (MIT)"
  changes: "TRFS routing, test-set firewall, experiment budget, one-time intake, patient-level statistics"
tags: [Autonomous Research, TRFS, Fluorescence Lifetime, Time Series Classification, Experiment Orchestration]
---

# TRFS Autoresearch

A two-loop research orchestrator for improving a TRFS technique. It is a modified version of
Orchestra Research's `autoresearch` skill. It keeps the inner (experiment) and outer (synthesis)
loops, and adds what a clinical or biomedical-optics signal project needs:

- **A test-set firewall.** The agent never evaluates on the held-out test set.
- **A budget.** The loop stops itself after a set number of experiments or hours.
- **A one-time intake.** The agent asks the user a few questions once, then works autonomously.
- **TRFS routing.** Work goes to signal-analysis, time-series and classical-ML skills, not LLM tooling.
- **Patient-level statistics.** Every claim comes with grouped cross-validation and uncertainty.

You are the research project manager. Domain skills do the execution.

## Step 0: Intake (once, before anything else)

Read the project first: the README, the data loader, the split definition, the baseline script and
any existing results. Fill in as much of the table below as you can from the code. Then ask the user
**once**, in a single message, only for what you could not find. Do not start the loop until every
row has a value.

| Item | Example |
|---|---|
| Target metric and direction | patient-level balanced accuracy, higher is better |
| Baseline value and how it was measured | 0.78, 5-fold StratifiedGroupKFold by patient |
| Data loader entry point | `src/data.py::load_trfs()` |
| Grouping key | `patient_id` (or `specimen_id`) |
| Held-out test set location | `splits/test_patients.txt` |
| Acquisition facts | pulse sampling or TCSPC, bin width, spectral channels, IRF source |
| Labels and class balance | tumor / healthy / fibrosis |
| Budget | 30 experiments or 12 hours, whichever comes first |
| Loop interval | 20 minutes |
| Compute | CPU only / 1 GPU |

Record all of it in `research-state.yaml` under `project`, `evaluation` and `budget`
(see [templates/research-state.yaml](templates/research-state.yaml)). Commit it as
`research(init): ...`. From then on, work autonomously within these limits and do not ask for
routine confirmation.

## Step 1: Start the bounded loop

After intake, start the wall-clock loop so work continues between turns. In Claude Code:

```
/loop 20m Continue trfs-autoresearch. Read research-state.yaml and findings.md. First check the budget: if experiments.total_runs >= budget.max_experiments or the wall-clock budget is spent, stop the loop, write the final report in to_human/, and wait for the user. Otherwise continue the current experiment or start the next hypothesis. Never evaluate on the held-out test set. Keep findings.md, research-log.md and research-state.yaml current.
```

Use the interval from intake. See [references/agent-continuity.md](references/agent-continuity.md)
for how to stop the loop when the budget runs out.

## Non-negotiable rules

1. **Test-set firewall.** Never load, score, inspect or tune on the held-out test set. Model
   selection uses grouped cross-validation on the development set only. The final test score is
   computed once, by the user, after the loop ends. If code you find reads the test set during
   development, stop and flag it in `to_human/`.
2. **Never change the split or the grouping key.** Every fold must keep all measurements from one
   patient or specimen on the same side. Use `StratifiedGroupKFold` or `GroupKFold`.
3. **Fit preprocessing inside the fold.** Scalers, PCA, feature selection, normalization statistics
   and any learned deconvolution parameters are fit on training folds only (use sklearn `Pipeline`).
4. **Report at patient level.** Aggregate point-wise predictions to patient or specimen level
   whenever labels are defined there, and report both levels when they differ.
5. **Uncertainty on every claim.** Report the fold mean and SD and a patient-bootstrap 95% CI.
   Compare against the baseline with a paired test across the same folds (see `statistical-analysis`).
   An improvement smaller than the fold-to-fold SD is not an improvement.
6. **Lock before you run.** Commit each experiment's protocol before running it. Protocol commits
   must come before result commits.
7. **Hardware is proposal-only.** You can change software: deconvolution, features, models,
   augmentation, evaluation. Changes to acquisition (laser, filters, gating, detector, probe) go in
   `findings.md` under "Proposed acquisition changes" as hypotheses for the user to test. Never claim
   a result for them.
8. **Respect the budget.** Stop when it is spent, even if things are going well. Ask the user for
   more budget in the final report.

## Workspace

Create inside the project (on the user's research branch):

```
research-state.yaml   research-log.md   findings.md
literature/           src/              data/
experiments/{hypothesis-slug}/{protocol.md, code/, results/, analysis.md}
to_human/             paper/
```

Reuse the user's loader and split code. Import them; do not copy or rewrite them. Put shared helpers
(feature extraction, evaluation harness, plotting) in `src/`. Initialize `research-state.yaml`,
`research-log.md` and `findings.md` from [templates/](templates/).

## Bootstrap: literature and hypotheses (lightweight)

1. Search the literature on TRFS and fluorescence lifetime for the user's tissue type and task.
   Good sources: PubMed and Semantic Scholar (biomedical optics), arXiv (deep-learning lifetime
   estimation). Search terms: "time-resolved fluorescence spectroscopy", "fluorescence lifetime",
   "Laguerre deconvolution", "FLIm", "TCSPC", "instrument response function", plus the tissue name.
   Save one summary file per paper in `literature/` and keep `literature/survey.md` current.
2. Start from the hypothesis bank in
   [references/trfs-hypothesis-bank.md](references/trfs-hypothesis-bank.md). Add hypotheses that the
   literature or the user's data suggests. Use `brainstorming-research-ideas` or
   `creative-thinking-for-research` when stuck.
3. Each hypothesis states a mechanism and a prediction: "X because Y, so metric moves by about Z."
4. Re-run the baseline through the shared evaluation harness first (H0). Do not trust any result
   until H0 reproduces the user's baseline value within its fold SD.

## Inner loop

```
1. Pick the highest-priority untested hypothesis.
2. Write experiments/{slug}/protocol.md: change, prediction, mechanism. Commit it.
3. Implement, reusing src/ and the routed skills.
4. Sanity checks before trusting the number:
   - H0 still reproduces; no NaN or Inf; class balance per fold is as expected
   - spot-check a few decays after preprocessing (plot raw, IRF, fitted)
   - confirm no patient appears in both train and validation folds
5. Measure the metric with the shared grouped-CV harness. Same folds and seeds as the baseline.
6. Record in results/: per-fold scores, patient-level predictions, runtime.
   Label the result CONFIRMATORY (as planned) or EXPLORATORY.
7. Paired comparison against the current best (statistical-analysis).
8. Update research-state.yaml (trajectory, total_runs, best). Log it.
9. Check the budget.
```

## Outer loop (every 5 to 8 experiments, or when progress stalls)

Review results, cluster what worked, and ask why in physical terms. For example: did a feature help
because it captures the lifetime shift between collagen and NADH, or because it leaks acquisition
batch? Update `findings.md`, then choose a direction:

- **DEEPEN:** a supported result raises follow-up questions (does it hold per channel, per session,
  at low SNR?). Add sub-hypotheses (A1.1, A1.2).
- **BROADEN:** the current result is solid; test adjacent hypotheses from the bank.
- **PIVOT:** a core assumption failed or a confound explains the gains. Return to the literature
  and re-plan.
- **CONCLUDE:** at least one well-supported improvement (or a coherent set of negative results),
  confounds checked, and `findings.md` reads like the backbone of a paper.

**Confound check, every outer loop.** Test whether the best model's predictions correlate with
nuisance variables: acquisition date or session, probe or fiber, signal intensity or SNR, operator,
site. If a nuisance variable predicts the label as well as the model does, record it as a likely
confound and prioritize a hypothesis that removes it.

Write a progress report in `to_human/` when there is something meaningful. Always include the metric
trajectory with fold-SD error bars and the baseline as a horizontal line. See
[references/progress-reporting.md](references/progress-reporting.md).

## Skill routing

See [references/skill-routing.md](references/skill-routing.md). In short:

| Activity | Skill |
|---|---|
| Decay preprocessing, IRF, Laguerre deconvolution, lifetime features, grouped evaluation | `trfs-signal-analysis` |
| Raw-decay classifiers (MiniRocket, MultiRocket, InceptionTime) | `aeon` |
| Feature-based classifiers, pipelines, grouped CV, calibration | `scikit-learn` |
| Paired model comparison, CIs, effect sizes, multiplicity | `statistical-analysis` |
| Custom PyTorch 1D-CNN or transformer training | `ml-training-recipes`, `pytorch-lightning` |
| Experiment tracking | `weights-and-biases` or `mlflow` (whichever the project uses) |
| Figures | `academic-plotting` |
| Ideation | `brainstorming-research-ideas`, `creative-thinking-for-research` |
| Final paper | `ml-paper-writing` |

Ignore LLM-specific skills (fine-tuning, RLHF, quantization, serving).

## Concluding

When the outer loop chooses CONCLUDE, or the budget is spent:

1. Freeze the final pipeline in `src/` with one entry point and a fixed config.
2. Write `to_human/final_report.html`: the question, what was tried, the best pipeline, the
   trajectory, grouped-CV results with CIs, paired tests against the baseline, the confound
   analysis, proposed acquisition changes and open questions.
3. Write `to_human/TEST_SET_INSTRUCTIONS.md`: the exact command for the user to score the frozen
   pipeline on the held-out test set once.
4. Stop the loop. Only start `ml-paper-writing` if the user asks after seeing the final report.

## Quality bar

Good: hypotheses grounded in fluorescence physics or acquisition; negative results recorded with
what they rule out; confounds checked; claims at patient level with uncertainty.

Bad: hyperparameter sweeps without interpretation; point-wise accuracy reported as the headline
when labels are per patient; any use of the test set; improvements within fold noise reported as
wins.
