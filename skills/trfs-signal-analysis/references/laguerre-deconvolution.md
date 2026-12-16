# Laguerre Deconvolution: Details and Choices

## Model

The measured decay is the IRF convolved with the intrinsic fluorescence impulse response:

    y(k) = dt * sum_m IRF(m) * h(k - m) + noise

h is expanded on discrete Laguerre functions b_j, j = 0..L-1:

    h(k) = sum_j c_j b_j(k)

so y = V c with V[:, j] = IRF * b_j. The coefficients come from linear least squares, which is fast
enough for real-time use and needs no initial guesses, unlike multi-exponential fitting.

The discrete Laguerre functions are computed with a stable recursion (verified against the closed
form in the tests):

    b_0(k) = sqrt(1 - alpha) * alpha^(k/2)
    b_j(0) = sqrt(alpha) * b_{j-1}(0)
    b_j(k) = sqrt(alpha) * b_j(k-1) + sqrt(alpha) * b_{j-1}(k) - b_{j-1}(k-1)

## Parameters

**alpha (0 < alpha < 1)** sets how slowly the basis functions decay. Larger alpha represents longer
lifetimes and tails.
- The functions are orthonormal on an infinite window. On a finite window, large alpha truncates the
  slow functions. Least squares does not need orthonormality, and tests show larger alpha fits long
  decays much better. For example, a 4 ns decay in a 16 ns window: alpha 0.76 (strictly orthonormal)
  gives a 0.13 ns lifetime error; alpha 0.9 gives under 0.001 ns.
- `default_alpha(K, L)` picks the largest alpha whose truncation error is at most 0.5, so the slowest
  functions reach about the end of the window.
- `select_alpha(X_train, ...)` searches between the strictly orthonormal value and a generous upper
  value, minimizing mean NMSE. Run it on training folds only. Use one alpha for all decays in a
  model, so coefficients mean the same thing across samples.

**order L** is the number of basis functions. Typical values are 8 to 16. Too low under-fits fast
components; too high fits noise, especially at low photon counts. Choose by NMSE on training data,
with a preference for the smallest L within noise of the best.

**constrained** adds h >= 0 and a non-increasing h. Physical fluorescence decays satisfy both. This
reduces artifacts at low SNR, at the cost of a slower solve (SLSQP). The constraint can bias decays
that legitimately have a rising component, such as an excited-state reaction; check the residuals.

## Outputs

- `tau_avg_ns`: intensity-weighted average lifetime, sum(t h) / sum(h), over the window. Lifetimes
  near or beyond the window length are underestimated because the window truncates them.
- `intensity`: sum(h) * dt, proportional to integrated fluorescence intensity with the IRF area
  normalized to 1.
- `coef / sum(h)`: shape-only coefficients, insensitive to absolute intensity.
- `nmse`: ||y - fit||^2 / ||y||^2. Use as a quality gate.

## IRF handling

- The IRF is normalized to unit area internally, so h is in units of the measured signal.
- Use the IRF from the same session, or per measurement, when it drifts. A shifted IRF directly
  biases lifetimes.
- Window and bin width of decay and IRF must match. Align the IRF to the decay's time axis before
  deconvolution; do not let the deconvolution absorb a timing offset.

## Background

Laguerre-expansion deconvolution for TRFS and FLIM is established in biomedical optics, including
fast constrained least-squares variants for near real-time use. The literature also uses Laguerre
coefficients directly as classification features. Search PubMed or Semantic Scholar for "Laguerre
deconvolution fluorescence lifetime" for the original papers before citing.
