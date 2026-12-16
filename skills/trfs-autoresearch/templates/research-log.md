# Research Log

Chronological record of research decisions and actions. Append-only.

| # | Date | Type | Summary |
|---|------|------|---------|
| | | | |

<!-- Entry types:
  intake       — one-time intake: metric, baseline, split, budget
  bootstrap    — literature search, hypothesis formation, baseline reproduction (H0)
  inner-loop   — experiment run and result
  outer-loop   — synthesis, confound check, direction decision
  pivot        — change in research direction
  report       — progress report written to to_human/
  conclude     — budget spent or question answered; loop stopped
-->

<!-- Illustrative example (fictional numbers):

| 1 | 2027-01-10 | intake | Metric: patient-level balanced accuracy, 5-fold StratifiedGroupKFold by patient_id. Baseline 0.781 ± 0.041. Test patients in splits/test.txt (firewalled). Budget: 30 runs / 12 h. |
| 2 | 2027-01-10 | bootstrap | H0 reproduces baseline: 0.779 ± 0.043. 9 papers saved. 6 hypotheses from the bank (A1, A2, B3, C1, C3, D3). |
| 3 | 2027-01-10 | inner-loop | A1 run_001: per-session IRF instead of global IRF. 0.802 ± 0.038 (paired Wilcoxon over folds p=0.06, patient-bootstrap delta CI [-0.004, 0.047]). Kept as exploratory gain; lifetimes in channel 2 shifted 0.15 ns. |
| 4 | 2027-01-10 | inner-loop | B3 run_002: added channel intensity ratios. 0.836 ± 0.030 vs run_001, delta CI [0.012, 0.058]. Kept. |
| 5 | 2027-01-11 | outer-loop | Confound check: acquisition session predicts label at 0.61 (chance 0.50); model at 0.836. Session effect partly removed by A1. Direction: DEEPEN on per-session normalization. |
-->
