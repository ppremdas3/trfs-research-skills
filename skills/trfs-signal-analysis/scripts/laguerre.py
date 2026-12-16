"""Laguerre deconvolution for time-resolved fluorescence spectroscopy (TRFS).

Model: the measured decay y(k) is the instrument response function (IRF) convolved with the
intrinsic fluorescence impulse response h(k). h is expanded on an orthonormal discrete Laguerre
basis b_j(k), j = 0..L-1:

    h(k) = sum_j c_j * b_j(k)
    y    = (IRF * h)[0:K] = V @ c,   V[:, j] = (IRF * b_j)[0:K]

The coefficients c are found by least squares. The optional constrained mode adds h >= 0 and a
monotonically non-increasing h (first differences <= 0), which reduces noise-driven artifacts at
low SNR.

Requires numpy and scipy. scikit-learn is optional (only for LaguerreFeatures).

Typical use:

    from laguerre import laguerre_deconvolve, laguerre_features
    fit = laguerre_deconvolve(decay, irf, dt_ns=0.08, order=12)
    fit.tau_avg_ns, fit.h, fit.coef, fit.nmse

    feats = laguerre_features(decays, irf, dt_ns=0.08, order=12)   # decays: (n, K) or (n, C, K)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

__all__ = [
    "laguerre_basis",
    "default_alpha",
    "truncation_error",
    "laguerre_deconvolve",
    "laguerre_features",
    "select_alpha",
    "LaguerreFit",
    "LaguerreFeatures",
]


def laguerre_basis(n_points: int, order: int, alpha: float) -> np.ndarray:
    """Orthonormal discrete Laguerre functions, shape (n_points, order).

    Uses the stable recursion
        b_0(k) = sqrt(1 - alpha) * alpha**(k/2)
        b_j(0) = sqrt(alpha) * b_{j-1}(0)
        b_j(k) = sqrt(alpha) * b_j(k-1) + sqrt(alpha) * b_{j-1}(k) - b_{j-1}(k-1)
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if order < 1 or n_points < 2:
        raise ValueError("order >= 1 and n_points >= 2 required")
    sa = np.sqrt(alpha)
    k = np.arange(n_points)
    B = np.zeros((n_points, order))
    B[:, 0] = np.sqrt(1.0 - alpha) * sa**k
    for j in range(1, order):
        B[0, j] = sa * B[0, j - 1]
        for t in range(1, n_points):
            B[t, j] = sa * B[t - 1, j] + sa * B[t, j - 1] - B[t - 1, j - 1]
    return B


def truncation_error(n_points: int, order: int, alpha: float) -> float:
    """Max deviation of B.T @ B from the identity within the window.

    Laguerre functions are orthonormal on an infinite window. If alpha is too large for the window,
    the slow, high-order functions are cut off and the basis is no longer orthonormal.
    """
    B = laguerre_basis(n_points, order, alpha)
    return float(np.abs(B.T @ B - np.eye(order)).max())


def default_alpha(n_points: int, order: int, tol: float = 0.5) -> float:
    """Default Laguerre scale: the largest alpha with truncation_error <= tol (bisection).

    Least squares does not need the basis to be orthonormal on the finite window. What matters is
    that the slow basis functions reach the end of the window, so long decays and their tails can be
    represented. tol=0.5 lets the slowest functions extend to about the window length. tol=1e-3 gives
    a strictly orthonormal basis, which fits long lifetimes poorly unless the window is very long.
    Tune with select_alpha() on training data for best results.
    """
    lo, hi = 0.01, 0.999
    if truncation_error(n_points, order, lo) > tol:
        raise ValueError(f"window of {n_points} points is too short for order {order}")
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if truncation_error(n_points, order, mid) <= tol:
            lo = mid
        else:
            hi = mid
    return float(lo)


@dataclass
class LaguerreFit:
    coef: np.ndarray          # (order,)
    h: np.ndarray             # intrinsic decay estimate, (K,)
    fitted: np.ndarray        # IRF * h, (K,)
    residual: np.ndarray      # y - fitted, (K,)
    nmse: float               # ||residual||^2 / ||y||^2
    tau_avg_ns: float         # intensity-weighted average lifetime: sum(t h) / sum(h)
    intensity: float          # sum(h) * dt
    alpha: float
    order: int


def _design_matrix(irf: np.ndarray, B: np.ndarray, dt_ns: float) -> np.ndarray:
    K = B.shape[0]
    V = np.empty_like(B)
    for j in range(B.shape[1]):
        V[:, j] = np.convolve(irf, B[:, j])[:K] * dt_ns
    return V


def _solve(V, y, B, constrained):
    coef, *_ = np.linalg.lstsq(V, y, rcond=None)
    if not constrained:
        return coef
    D = np.diff(np.eye(B.shape[0]), axis=0)  # first differences
    DB = D @ B
    cons = [
        {"type": "ineq", "fun": lambda c: B @ c, "jac": lambda c: B},          # h >= 0
        {"type": "ineq", "fun": lambda c: -(DB @ c), "jac": lambda c: -DB},     # non-increasing
    ]
    VtV, Vty = V.T @ V, V.T @ y
    res = minimize(
        lambda c: 0.5 * c @ VtV @ c - Vty @ c,
        coef,
        jac=lambda c: VtV @ c - Vty,
        constraints=cons,
        method="SLSQP",
        options={"maxiter": 500, "ftol": 1e-12},
    )
    return res.x if res.success else coef


def laguerre_deconvolve(
    decay,
    irf,
    dt_ns: float,
    order: int = 12,
    alpha: float | None = None,
    constrained: bool = False,
    normalize_irf: bool = True,
) -> LaguerreFit:
    """Deconvolve one decay. decay and irf are 1D arrays of the same length K (same bin width)."""
    y = np.asarray(decay, dtype=float)
    irf = np.asarray(irf, dtype=float)
    if y.ndim != 1 or irf.shape != y.shape:
        raise ValueError("decay and irf must be 1D arrays of equal length")
    if normalize_irf:
        s = irf.sum() * dt_ns
        if s <= 0:
            raise ValueError("IRF must have positive area")
        irf = irf / s
    K = y.size
    a = default_alpha(K, order) if alpha is None else float(alpha)
    B = laguerre_basis(K, order, a)
    V = _design_matrix(irf, B, dt_ns)
    coef = _solve(V, y, B, constrained)
    h = B @ coef
    fitted = V @ coef
    resid = y - fitted
    denom = float(y @ y) or 1.0
    t = np.arange(K) * dt_ns
    hs = h.sum()
    tau = float((t * h).sum() / hs) if hs > 0 else float("nan")
    return LaguerreFit(coef, h, fitted, resid, float(resid @ resid) / denom, tau, float(hs * dt_ns), a, order)


def laguerre_features(decays, irf, dt_ns, order=12, alpha=None, constrained=False):
    """Features for many decays.

    decays: (n, K) or (n, C, K) for C spectral channels.
    irf:    (K,), (C, K) for one IRF per channel, or the same shape as decays for per-measurement IRFs.

    Returns a dict of arrays, each (n, C):
        tau_avg_ns, intensity, nmse, and coef of shape (n, C, order) normalized by sum(h)
        (shape-only Laguerre coefficients, insensitive to absolute intensity).
    Also returns 'intensity_ratio' (n, C): per-channel intensity / total intensity across channels.
    """
    X = np.asarray(decays, dtype=float)
    if X.ndim == 2:
        X = X[:, None, :]
    n, C, K = X.shape
    irf = np.asarray(irf, dtype=float)
    if irf.ndim == 1 and irf.shape == (K,):
        shared = np.broadcast_to(irf, (C, K))       # one IRF for all channels and measurements
    elif irf.shape == (C, K) and not (C == 1 and n != 1 and irf.shape == (n, K)):
        shared = irf                                 # one IRF per channel
    elif irf.shape == X.shape or (C == 1 and irf.shape == (n, K)):
        shared = None                                # one IRF per measurement
        irf = irf.reshape(n, C, K)
    else:
        raise ValueError(f"irf shape {irf.shape} incompatible with decays {X.shape}")

    a = default_alpha(K, order) if alpha is None else float(alpha)
    B = laguerre_basis(K, order, a)
    t = np.arange(K) * dt_ns

    def design(r):
        area = r.sum() * dt_ns
        if area <= 0:
            raise ValueError("IRF must have positive area")
        return _design_matrix(r / area, B, dt_ns)

    V_shared = [design(shared[c]) for c in range(C)] if shared is not None else None
    out = {k: np.full((n, C), np.nan) for k in ("tau_avg_ns", "intensity", "nmse")}
    out["coef"] = np.full((n, C, order), np.nan)
    for i in range(n):
        for c in range(C):
            V = V_shared[c] if V_shared is not None else design(irf[i, c])
            y = X[i, c]
            coef = _solve(V, y, B, constrained)
            h = B @ coef
            resid = y - V @ coef
            hs = h.sum()
            out["tau_avg_ns"][i, c] = (t * h).sum() / hs if hs > 0 else np.nan
            out["intensity"][i, c] = hs * dt_ns
            out["nmse"][i, c] = (resid @ resid) / ((y @ y) or 1.0)
            out["coef"][i, c] = coef / hs if hs != 0 else np.nan
    total = out["intensity"].sum(axis=1, keepdims=True)
    out["intensity_ratio"] = out["intensity"] / np.where(total == 0, np.nan, total)
    out["alpha"] = a
    return out


def select_alpha(decays, irf, dt_ns, order=12, grid=None, constrained=False):
    """Pick alpha minimizing mean NMSE over the given (training-fold) decays. Returns (alpha, scores)."""
    X = np.asarray(decays, dtype=float)
    K = X.shape[-1]
    if grid is None:
        a_lo = default_alpha(K, order, tol=1e-3)   # strictly orthonormal
        a_hi = default_alpha(K, order, tol=0.9)    # slowest functions well past the window
        grid = np.linspace(a_lo, a_hi, 15)
    scores = {}
    for a in grid:
        f = laguerre_features(X, irf, dt_ns, order=order, alpha=float(a), constrained=constrained)
        scores[float(a)] = float(np.nanmean(f["nmse"]))
    best = min(scores, key=scores.get)
    return best, scores


try:  # optional scikit-learn transformer
    from sklearn.base import BaseEstimator, TransformerMixin

    class LaguerreFeatures(BaseEstimator, TransformerMixin):
        """sklearn transformer: (n, C, K) or (n, K) decays -> flat feature matrix.

        Fixed IRF per channel (pass irf of shape (K,) or (C, K)). If tune_alpha is True, alpha is
        chosen on the training data in fit(), so it is fit inside each CV fold.
        """

        def __init__(self, irf=None, dt_ns=1.0, order=12, alpha=None, tune_alpha=False,
                     constrained=False, include=("tau_avg_ns", "intensity_ratio", "coef")):
            self.irf = irf
            self.dt_ns = dt_ns
            self.order = order
            self.alpha = alpha
            self.tune_alpha = tune_alpha
            self.constrained = constrained
            self.include = include

        def fit(self, X, y=None):
            if self.tune_alpha:
                self.alpha_, _ = select_alpha(X, self.irf, self.dt_ns, self.order, constrained=self.constrained)
            else:
                X_ = np.asarray(X)
                self.alpha_ = self.alpha if self.alpha is not None else default_alpha(X_.shape[-1], self.order)
            return self

        def transform(self, X):
            f = laguerre_features(X, self.irf, self.dt_ns, self.order, self.alpha_, self.constrained)
            n = np.asarray(X).shape[0]
            return np.hstack([np.asarray(f[k]).reshape(n, -1) for k in self.include])

except ImportError:  # pragma: no cover
    LaguerreFeatures = None
