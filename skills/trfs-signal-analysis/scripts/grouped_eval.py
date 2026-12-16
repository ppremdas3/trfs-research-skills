"""Patient-grouped evaluation harness for TRFS classifiers.

Every experiment in a TRFS project should be scored through one harness like this, so results are
comparable: same folds, same seeds, same patient-level aggregation, same uncertainty estimates.

What it does
- Grouped (optionally stratified) K-fold over the development set only, repeated over seeds.
- Checks that no group (patient or specimen) appears in both train and validation folds.
- Out-of-fold class probabilities per measurement, aggregated to group level.
- Per-fold metric at group level (and measurement level), mean and SD.
- Patient-bootstrap 95% CI of the metric and of the paired difference between two models.
- Paired comparison of two models across identical folds.

It never touches a held-out test set: pass only development data.

Requires numpy, scipy, scikit-learn.

    from grouped_eval import evaluate, compare
    res_a = evaluate(make_baseline, X, y, groups, n_splits=5, seeds=(0, 1, 2))
    res_b = evaluate(make_candidate, X, y, groups, n_splits=5, seeds=(0, 1, 2))
    cmp = compare(res_a, res_b)
    print(res_b["summary"], cmp)

make_model is a zero-argument callable returning a fresh, unfitted sklearn-style estimator with
fit() and predict_proba(). Put all preprocessing inside it (Pipeline), so it is fit per fold.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

__all__ = [
    "make_folds",
    "check_no_group_leakage",
    "aggregate_by_group",
    "balanced_accuracy_from_proba",
    "auc_from_proba",
    "evaluate",
    "compare",
    "bootstrap_ci",
]


# ----------------------------------------------------------------------------- metrics

def balanced_accuracy_from_proba(y_true, proba, classes):
    return balanced_accuracy_score(y_true, np.asarray(classes)[np.argmax(proba, axis=1)])


def auc_from_proba(y_true, proba, classes):
    """Binary: AUC of the positive (second) class. Multiclass: macro one-vs-rest AUC."""
    if len(classes) == 2:
        return roc_auc_score(y_true == classes[1], proba[:, 1])
    return roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=classes)


# ----------------------------------------------------------------------------- folds

def make_folds(y, groups, n_splits=5, seed=0, stratified=True):
    """List of (train_idx, val_idx). Stratified by the group's label when labels are per group."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    n_groups = np.unique(groups).size
    if n_groups < n_splits:
        raise ValueError(f"{n_groups} groups cannot make {n_splits} folds")
    if stratified:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(splitter.split(np.zeros(len(y)), y, groups))
    else:
        # GroupKFold has no shuffle in older sklearn; permute group ids for seed variation
        rng = np.random.default_rng(seed)
        uniq = np.unique(groups)
        remap = dict(zip(uniq, rng.permutation(uniq.size)))
        g2 = np.array([remap[g] for g in groups])
        folds = list(GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, g2))
    for tr, va in folds:
        check_no_group_leakage(tr, va, groups)
    return folds


def check_no_group_leakage(train_idx, val_idx, groups):
    groups = np.asarray(groups)
    overlap = set(groups[train_idx]) & set(groups[val_idx])
    if overlap:
        raise AssertionError(f"group leakage: {sorted(overlap)[:10]} in both train and validation")


# ----------------------------------------------------------------------------- aggregation

def aggregate_by_group(proba, y, groups, method="mean"):
    """Aggregate measurement-level probabilities to group level.

    method: 'mean' (mean probability), 'median', 'vote' (fraction of argmax votes), or
    'trimmed' (10% trimmed mean). Returns (group_ids, group_proba, group_label).
    The group label is the most common measurement label; a warning field is not raised here, but
    evaluate() reports how many groups have mixed labels.
    """
    proba = np.asarray(proba, dtype=float)
    y = np.asarray(y)
    groups = np.asarray(groups)
    gids = np.unique(groups)
    out_p = np.empty((gids.size, proba.shape[1]))
    out_y = np.empty(gids.size, dtype=y.dtype)
    for i, g in enumerate(gids):
        m = groups == g
        p = proba[m]
        if method == "mean":
            out_p[i] = p.mean(axis=0)
        elif method == "median":
            out_p[i] = np.median(p, axis=0)
        elif method == "trimmed":
            out_p[i] = stats.trim_mean(p, 0.1, axis=0)
        elif method == "vote":
            out_p[i] = np.bincount(p.argmax(axis=1), minlength=p.shape[1]) / p.shape[0]
        else:
            raise ValueError(method)
        vals, counts = np.unique(y[m], return_counts=True)
        out_y[i] = vals[np.argmax(counts)]
    s = out_p.sum(axis=1, keepdims=True)
    out_p = out_p / np.where(s == 0, 1, s)
    return gids, out_p, out_y


# ----------------------------------------------------------------------------- bootstrap

def bootstrap_ci(values_fn, n_units, n_boot=2000, seed=0, alpha=0.05):
    """Percentile CI by resampling units (groups) with replacement. values_fn(idx) -> float."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_units, n_units)
        try:
            v = values_fn(idx)
        except ValueError:  # e.g. a resample with one class only
            continue
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < n_boot * 0.5:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


# ----------------------------------------------------------------------------- main API

def evaluate(make_model, X, y, groups, n_splits=5, seeds=(0,), stratified=True,
             metric=balanced_accuracy_from_proba, aggregate="mean", fit_kwargs=None,
             n_boot=2000):
    """Grouped CV evaluation. Returns a dict with per-fold scores, OOF predictions and a summary.

    X can be any array indexable by integer arrays (e.g. (n, C, K) decays or (n, F) features).
    """
    X = X if hasattr(X, "__getitem__") else np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray(groups)
    classes = np.unique(y)
    fit_kwargs = fit_kwargs or {}

    mixed = sum(np.unique(y[groups == g]).size > 1 for g in np.unique(groups))
    fold_records = []
    oof = {}
    for seed in seeds:
        folds = make_folds(y, groups, n_splits, seed, stratified)
        oof_p = np.full((len(y), classes.size), np.nan)
        for f, (tr, va) in enumerate(folds):
            model = make_model()
            if hasattr(model, "get_params"):
                model = clone(model)
            model.fit(X[tr], y[tr], **fit_kwargs)
            p = np.asarray(model.predict_proba(X[va]))
            model_classes = getattr(model, "classes_", classes)
            p_full = np.zeros((len(va), classes.size))
            for j, c in enumerate(model_classes):
                p_full[:, np.searchsorted(classes, c)] = p[:, j]
            oof_p[va] = p_full
            gids, gp, gy = aggregate_by_group(p_full, y[va], groups[va], aggregate)
            rec = {"seed": seed, "fold": f, "n_val_groups": int(gids.size)}
            try:
                rec["group_score"] = float(metric(gy, gp, classes))
            except ValueError:
                rec["group_score"] = float("nan")
            try:
                rec["measurement_score"] = float(metric(y[va], p_full, classes))
            except ValueError:
                rec["measurement_score"] = float("nan")
            fold_records.append(rec)
        oof[seed] = oof_p

    gs = np.array([r["group_score"] for r in fold_records])
    ms = np.array([r["measurement_score"] for r in fold_records])

    # pooled out-of-fold, group-level, bootstrap over groups (first seed)
    s0 = seeds[0]
    gids, gp, gy = aggregate_by_group(oof[s0], y, groups, aggregate)
    pooled = float(metric(gy, gp, classes))
    ci = bootstrap_ci(lambda idx: metric(gy[idx], gp[idx], classes), gids.size, n_boot, seed=s0)

    summary = {
        "group_score_mean": float(np.nanmean(gs)),
        "group_score_fold_sd": float(np.nanstd(gs, ddof=1)) if gs.size > 1 else float("nan"),
        "measurement_score_mean": float(np.nanmean(ms)),
        "pooled_group_score": pooled,
        "pooled_group_score_ci95": ci,
        "n_groups": int(np.unique(groups).size),
        "n_measurements": int(len(y)),
        "groups_with_mixed_labels": int(mixed),
        "n_splits": n_splits,
        "seeds": list(seeds),
        "aggregate": aggregate,
    }
    return {"folds": fold_records, "oof_proba": oof, "classes": classes, "groups": groups,
            "y": y, "summary": summary, "metric": metric, "aggregate": aggregate}


def compare(res_a, res_b, n_boot=2000):
    """Paired comparison of two evaluate() results run with the same folds and seeds.

    Returns the mean per-fold difference (b - a), a Wilcoxon signed-rank test across folds, and a
    patient-bootstrap CI of the pooled group-level difference.
    """
    fa = {(r["seed"], r["fold"]): r["group_score"] for r in res_a["folds"]}
    fb = {(r["seed"], r["fold"]): r["group_score"] for r in res_b["folds"]}
    if fa.keys() != fb.keys():
        raise ValueError("results were not produced with the same seeds and folds")
    keys = sorted(fa)
    d = np.array([fb[k] - fa[k] for k in keys])
    d = d[np.isfinite(d)]
    if d.size >= 2 and np.any(d != 0):
        w = stats.wilcoxon(d)
        p_w = float(w.pvalue)
    else:
        p_w = float("nan")

    if not np.array_equal(res_a["y"], res_b["y"]) or not np.array_equal(res_a["groups"], res_b["groups"]):
        raise ValueError("results were computed on different data")
    classes, y, groups, metric = res_a["classes"], res_a["y"], res_a["groups"], res_a["metric"]
    s0 = res_a["summary"]["seeds"][0]
    gids, pa, gy = aggregate_by_group(res_a["oof_proba"][s0], y, groups, res_a["aggregate"])
    _, pb, _ = aggregate_by_group(res_b["oof_proba"][s0], y, groups, res_b["aggregate"])
    delta = float(metric(gy, pb, classes) - metric(gy, pa, classes))
    ci = bootstrap_ci(lambda idx: metric(gy[idx], pb[idx], classes) - metric(gy[idx], pa[idx], classes),
                      gids.size, n_boot, seed=s0)
    return {
        "mean_fold_delta": float(d.mean()) if d.size else float("nan"),
        "fold_delta_sd": float(d.std(ddof=1)) if d.size > 1 else float("nan"),
        "wilcoxon_p": p_w,
        "n_paired_folds": int(d.size),
        "pooled_group_delta": delta,
        "pooled_group_delta_ci95": ci,
        "note": ("Folds overlap in training data, so the Wilcoxon p-value is approximate. "
                 "Treat a CI that excludes 0 together with a consistent fold-wise sign as evidence."),
    }
