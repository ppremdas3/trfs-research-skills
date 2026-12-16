# Agent Continuity: a Bounded Loop

trfs-autoresearch keeps working between turns with a wall-clock loop, like the original
autoresearch. Unlike the original, the loop has a budget and stops itself.

## Start the loop (after intake)

In Claude Code, run:

```
/loop 20m Continue trfs-autoresearch. Read research-state.yaml and findings.md. First check the budget: if experiments.total_runs >= budget.max_experiments or the wall-clock budget is spent, stop the loop, write the final report in to_human/, and wait for the user. Otherwise continue the current experiment or start the next hypothesis. Never evaluate on the held-out test set. Keep findings.md, research-log.md and research-state.yaml current.
```

Use the interval agreed at intake. Record the start time in `budget.started_at`.

## On every tick

1. Read `research-state.yaml` and `findings.md`.
2. **Budget check first.** Stop if either is true:
   - `experiments.total_runs >= budget.max_experiments`
   - now minus `budget.started_at` is at least `budget.max_wall_hours`
3. Check health: is the running experiment alive, did it error, is anything diverging?
4. On track: continue. Broken: diagnose and fix, then continue. Idle: start the next hypothesis.

A tick is a nudge, not a restart. If the previous work is not finished, keep going. Do not start a
duplicate run.

## Stopping the loop

When the budget is spent, or the outer loop chooses CONCLUDE:

1. Write `to_human/final_report.html` and `to_human/TEST_SET_INSTRUCTIONS.md`.
2. Set `project.status: concluded` (or `paused` if budget ran out mid-question).
3. End the loop:
   - self-paced `/loop` (no interval): stop it with the wake-up scheduler's stop option
   - fixed-interval `/loop` or a cron job: delete the scheduled job (for example with CronDelete
     after CronList)
   - if you cannot end it yourself, tell the user to type "stop the loop", and on later ticks do
     nothing but confirm the project is concluded
4. Tell the user what was done and what budget would be needed to continue.

## User control

The user can stop at any time by saying "stop the loop", or change the budget by editing
`research-state.yaml`. Re-read the budget on every tick so edits take effect.

## Context recovery

Your memory between ticks is `research-state.yaml`, `findings.md` and `research-log.md`. Update them
after every experiment and reflection.
