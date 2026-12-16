"""Synthetic checks for laguerre.py and grouped_eval.py. Run: python -m pytest tests/ -q"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from laguerre import (  # noqa: E402
    LaguerreFeatures, default_alpha, laguerre_basis, truncation_error, laguerre_deconvolve, laguerre_features, select_alpha,
)

DT = 0.08   # ns per bin
K = 200     # 16 ns window


def gaussian_irf(center_ns=1.5, fwhm_ns=0.4):
    t = np.arange(K) * DT
    s = fwhm_ns / 2.3548
    return np.exp(-0.5 * ((t - center_ns) / s) ** 2)


def measured(taus, amps, irf, scale=1000.0, noise=0.0, rng=None):
    t = np.arange(K) * DT
    h = sum(a * np.exp(-t / tau) for a, tau in zip(amps, taus))
    irf_n = irf / (irf.sum() * DT)
    y = np.convolve(irf_n, h)[:K] * DT * scale
    if noise:
        rng = rng or np.random.default_rng(0)
        y = rng.poisson(np.clip(y, 0, None) * noise) / noise
    return y


def avg_lifetime(taus, amps):
    """Intensity-weighted average lifetime over the finite window (numerical)."""
    t = np.arange(K) * DT
    h = sum(a * np.exp(-t / tau) for a, tau in zip(amps, taus))
    return (t * h).sum() / h.sum()


def test_basis_orthonormal_on_long_window():
    B = laguerre_basis(1000, 10, 0.9)
    assert np.allclose(B.T @ B, np.eye(10), atol=1e-9)


def test_basis_matches_closed_form():
    from math import comb
    a, B = 0.8, laguerre_basis(50, 6, 0.8)
    closed = lambda k, j: a ** ((k - j) / 2) * np.sqrt(1 - a) * sum(
        (-1) ** i * comb(k, i) * comb(j, i) * a ** (j - i) * (1 - a) ** i for i in range(j + 1))
    C = np.array([[closed(k, j) for j in range(6)] for k in range(50)])
    assert np.allclose(B, C, atol=1e-12)


def test_default_alpha_bisection():
    for tol in (1e-3, 0.5):
        a = default_alpha(K, 12, tol=tol)
        assert truncation_error(K, 12, a) <= tol
        assert truncation_error(K, 12, min(a + 0.02, 0.999)) > tol
    assert default_alpha(K, 12, tol=0.5) > default_alpha(K, 12, tol=1e-3)


@pytest.mark.parametrize("tau", [1.0, 2.5, 4.0])
def test_mono_exponential_lifetime(tau):
    irf = gaussian_irf()
    y = measured([tau], [1.0], irf)
    fit = laguerre_deconvolve(y, irf, DT, order=12)
    assert fit.nmse < 1e-4
    assert abs(fit.tau_avg_ns - avg_lifetime([tau], [1.0])) < 0.05


def test_biexponential_average_lifetime():
    irf = gaussian_irf()
    taus, amps = [0.6, 3.5], [0.7, 0.3]
    y = measured(taus, amps, irf)
    fit = laguerre_deconvolve(y, irf, DT, order=12)
    assert abs(fit.tau_avg_ns - avg_lifetime(taus, amps)) < 0.08


def test_constrained_is_nonnegative_and_monotone_under_noise():
    irf = gaussian_irf()
    y = measured([2.0], [1.0], irf, noise=0.5)
    fit = laguerre_deconvolve(y, irf, DT, order=12, constrained=True)
    assert fit.h.min() >= -1e-6
    assert np.all(np.diff(fit.h) <= 1e-6)
    assert abs(fit.tau_avg_ns - avg_lifetime([2.0], [1.0])) < 0.3


def test_noisy_long_lifetime_with_selected_alpha():
    irf = gaussian_irf()
    rng = np.random.default_rng(5)
    train = np.stack([measured([t], [1.0], irf, noise=2.0, rng=rng) for t in (2.0, 3.0, 4.0, 5.0)])
    a, _ = select_alpha(train, irf, DT, order=10, constrained=True)
    y = measured([4.0], [1.0], irf, noise=2.0, rng=rng)
    fit = laguerre_deconvolve(y, irf, DT, order=10, alpha=a, constrained=True)
    assert abs(fit.tau_avg_ns - avg_lifetime([4.0], [1.0])) < 0.25


def test_features_shapes_and_ratio():
    irf = gaussian_irf()
    rng = np.random.default_rng(1)
    X = np.stack([np.stack([measured([2.0], [1.0], irf, scale=s1), measured([4.0], [1.0], irf, scale=s2)])
                  for s1, s2 in rng.uniform(500, 1500, size=(6, 2))])
    f = laguerre_features(X, np.stack([irf, irf]), DT, order=10)
    assert f["tau_avg_ns"].shape == (6, 2)
    assert f["coef"].shape == (6, 2, 10)
    assert np.allclose(f["intensity_ratio"].sum(axis=1), 1.0)
    assert np.all(f["tau_avg_ns"][:, 1] > f["tau_avg_ns"][:, 0])
    # per-measurement IRF gives the same result when IRFs are identical
    f2 = laguerre_features(X, np.broadcast_to(irf, X.shape).copy(), DT, order=10, alpha=f["alpha"])
    assert np.allclose(f["tau_avg_ns"], f2["tau_avg_ns"])


def test_select_alpha_and_transformer():
    irf = gaussian_irf()
    X = np.stack([measured([t], [1.0], irf) for t in (1.0, 2.0, 3.0, 4.0)])
    a, scores = select_alpha(X, irf, DT, order=10)
    assert 0 < a < 1 and scores[a] == min(scores.values())
    tr = LaguerreFeatures(irf=irf, dt_ns=DT, order=10, tune_alpha=True).fit(X)
    Z = tr.transform(X)
    assert Z.shape == (4, 1 + 1 + 10)


# ----------------------------------------------------------------------------- grouped_eval

from grouped_eval import compare, evaluate, make_folds  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


def synthetic_patients(n_patients=40, per_patient=8, effect=1.0, seed=0):
    rng = np.random.default_rng(seed)
    X, y, g = [], [], []
    for p in range(n_patients):
        label = p % 2
        patient_offset = rng.normal(0, 0.5, size=3)      # patient-specific shift (realistic)
        for _ in range(per_patient):
            x = rng.normal(0, 1, size=3) + patient_offset
            x[0] += effect * label
            X.append(x); y.append(label); g.append(f"P{p:03d}")
    return np.array(X), np.array(y), np.array(g)


def test_folds_have_no_leakage():
    X, y, g = synthetic_patients()
    for tr, va in make_folds(y, g, 5, seed=3):
        assert not set(g[tr]) & set(g[va])


def test_evaluate_and_compare():
    X, y, g = synthetic_patients(effect=1.5)
    base = evaluate(lambda: DummyClassifier(strategy="prior"), X, y, g, n_splits=5, seeds=(0, 1), n_boot=300)
    cand = evaluate(lambda: make_pipeline(StandardScaler(), LogisticRegression()), X, y, g,
                    n_splits=5, seeds=(0, 1), n_boot=300)
    assert len(base["folds"]) == 10
    assert abs(base["summary"]["group_score_mean"] - 0.5) < 1e-9
    assert cand["summary"]["group_score_mean"] > 0.8
    lo, hi = cand["summary"]["pooled_group_score_ci95"]
    assert lo <= cand["summary"]["pooled_group_score"] <= hi
    c = compare(base, cand, n_boot=300)
    assert c["mean_fold_delta"] > 0.3
    assert c["pooled_group_delta_ci95"][0] > 0


def test_laguerre_features_inside_grouped_pipeline():
    """LaguerreFeatures(tune_alpha=True) is refit per fold inside evaluate()."""
    irf = gaussian_irf()
    rng = np.random.default_rng(2)
    X, y, g = [], [], []
    for p in range(16):
        label = p % 2
        base = 2.0 + 0.8 * label + rng.normal(0, 0.1)
        for _ in range(4):
            X.append(measured([base + rng.normal(0, 0.15)], [1.0], irf, noise=1.0, rng=rng))
            y.append(label); g.append(p)
    X, y, g = np.array(X), np.array(y), np.array(g)
    make = lambda: make_pipeline(LaguerreFeatures(irf=irf, dt_ns=DT, order=8, tune_alpha=True),
                                 StandardScaler(), LogisticRegression(max_iter=2000))
    res = evaluate(make, X, y, g, n_splits=4, seeds=(0,), n_boot=200)
    assert res["summary"]["group_score_mean"] > 0.8
