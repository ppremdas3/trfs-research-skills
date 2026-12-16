# TRFS Research Skills

Agent skills for improving time-resolved fluorescence spectroscopy (TRFS) analysis and
classification with Claude Code or any agent that supports the Agent Skills format.

The centerpiece is **`trfs-autoresearch`**, a bounded, TRFS-aware version of Orchestra Research's
`autoresearch` loop. It routes work to a TRFS signal-analysis skill and three customized scientific
skills.

## Skills

| Skill | What it does | Origin |
|---|---|---|
| [`trfs-autoresearch`](skills/trfs-autoresearch/SKILL.md) | Autonomous experiment and synthesis loop with a test-set firewall, an experiment budget, one-time intake, TRFS routing and a hypothesis bank | Modified from Orchestra `autoresearch` |
| [`trfs-signal-analysis`](skills/trfs-signal-analysis/SKILL.md) | Decay inspection and conditioning, Laguerre deconvolution, lifetime features, patient-grouped evaluation, confound checks. Tested Python scripts | New |
| [`aeon`](skills/aeon/SKILL.md) | Time-series classification of raw decays (MiniRocket, MultiRocket, InceptionTime) | K-Dense, plus TRFS notes |
| [`scikit-learn`](skills/scikit-learn/SKILL.md) | Feature-based classifiers, grouped CV pipelines, calibration | K-Dense, plus TRFS notes |
| [`statistical-analysis`](skills/statistical-analysis/SKILL.md) | Paired model comparison, CIs, effect sizes, multiplicity | K-Dense, plus TRFS notes |

`trfs-autoresearch` also uses these skills from the Orchestra AI Research Skills set when they are
installed: `ml-training-recipes`, `pytorch-lightning`, `weights-and-biases` or `mlflow`,
`academic-plotting`, `brainstorming-research-ideas`, `creative-thinking-for-research`,
`ml-paper-writing`. Without them it uses the underlying libraries directly.

## What changed from the original autoresearch

| Original | trfs-autoresearch |
|---|---|
| Never asks the user | Asks once at intake (metric, baseline, split, test-set location, budget), then autonomous |
| `/loop` runs indefinitely ("never stop") | Budget of N experiments or H hours; stops the loop itself and writes a final report |
| Routes to LLM training, fine-tuning, serving skills | Routes to TRFS signal analysis, aeon, scikit-learn, statistics |
| Evaluation left to the agent | Shared patient-grouped CV harness; held-out test set is never touched; user scores it once at the end |
| Metric delta as evidence | Fold SD, patient-bootstrap CI and paired tests required for every claim |
| — | Confound check (session, probe, SNR, operator) every outer loop |
| — | Hardware or acquisition changes are proposals only |

## Requirements

- Python 3.11+ (3.12+ for `statistical-analysis`)
- `numpy`, `scipy`, `scikit-learn`; `aeon` for raw-decay models; `pytest` to run the tests

## Install

Clone, then copy the skills into your personal skills folder (or a project's `.claude/skills/`):

```bash
git clone https://github.com/ppremdas3/trfs-research-skills.git
cp -R trfs-research-skills/skills/* ~/.claude/skills/
```

The copy does not touch the original `autoresearch`; `trfs-autoresearch` has a different name. If
you already have K-Dense's `aeon`, `scikit-learn` or `statistical-analysis` installed, these copies
replace them (they are the same skills plus TRFS notes). Start a new Claude Code session after
copying.

Check the scripts in a fresh environment:

```bash
cd trfs-research-skills/skills/trfs-signal-analysis && python -m pytest tests/ -q
```

## Use

On a research branch of a TRFS project that already has a data loader, a patient-level split, a
baseline and a target metric:

```text
Use the trfs-autoresearch skill on this project.
```

The agent reads the project, asks once for anything missing (metric, baseline, test-set location,
budget), starts a bounded `/loop`, and writes progress reports to `to_human/`. Say "stop the loop"
at any time. When the budget is spent it writes `to_human/final_report.html` and instructions for
scoring the frozen pipeline on the test set, which you run once yourself.

## Licenses

Repository content: MIT. Third-party parts keep their licenses and attribution; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
