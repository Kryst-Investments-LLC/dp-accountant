"""RDP / Gaussian DP accountant.

Implements the standard Renyi Differential Privacy accountant for the
sub-sampled Gaussian mechanism, then converts to (epsilon, delta)-DP via the
RDP-to-DP conversion bound:

    eps(delta) = min_alpha [ rdp(alpha) + log(1/delta) / (alpha - 1) ]

The implementation follows Mironov (2017) "Renyi Differential Privacy" and
Wang, Balle, Kasiviswanathan (2019) "Subsampled Renyi Differential Privacy
and Analytical Moments Accountant" (Proposition 5).

For the Laplace mechanism, we use the closed-form pure-DP result
    eps = sensitivity / b * steps  (composition by basic composition theorem)
with delta=0 contribution. Sub-sampling for Laplace uses the simple
amplification bound eps' = log(1 + q*(exp(eps)-1)).
"""
from __future__ import annotations

import math
from collections.abc import Iterable

# Standard alphas used by Tensorflow Privacy / Opacus for the moments accountant.
DEFAULT_ALPHAS: tuple[float, ...] = tuple(
    [1 + x / 10.0 for x in range(1, 100)] + list(range(11, 64)) + [128, 256, 512]
)


def _rdp_gaussian(alpha: float, noise_multiplier: float) -> float:
    """RDP of the (non-subsampled) Gaussian mechanism with sigma=noise_multiplier."""
    if noise_multiplier <= 0:
        return math.inf
    return alpha / (2.0 * noise_multiplier**2)


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    return max(a, b) + math.log1p(math.exp(-abs(a - b)))


def _log_sub(a: float, b: float) -> float:
    if b == -math.inf:
        return a
    if a <= b:
        return -math.inf
    return a + math.log1p(-math.exp(b - a))


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _rdp_subsampled_gaussian_int(alpha_int: int, q: float, noise_multiplier: float) -> float:
    """RDP at integer alpha for sub-sampled Gaussian (Wang et al., 2019)."""
    if q == 0.0:
        return 0.0
    if q == 1.0:
        return _rdp_gaussian(alpha_int, noise_multiplier)
    log_a = -math.inf
    for i in range(alpha_int + 1):
        log_term = (
            _log_comb(alpha_int, i)
            + i * math.log(q)
            + (alpha_int - i) * math.log1p(-q)
            + (i * i - i) / (2.0 * noise_multiplier**2)
        )
        log_a = _log_add(log_a, log_term)
    return log_a / (alpha_int - 1) if alpha_int > 1 else 0.0


def _rdp_subsampled_gaussian(alpha: float, q: float, noise_multiplier: float) -> float:
    if alpha == int(alpha):
        return _rdp_subsampled_gaussian_int(int(alpha), q, noise_multiplier)
    # Linear interpolation between adjacent integer alphas (conservative upper bound).
    lo = math.floor(alpha)
    hi = lo + 1
    rdp_lo = _rdp_subsampled_gaussian_int(lo, q, noise_multiplier)
    rdp_hi = _rdp_subsampled_gaussian_int(hi, q, noise_multiplier)
    frac = alpha - lo
    return (1 - frac) * rdp_lo + frac * rdp_hi


def rdp_for_gaussian(
    noise_multiplier: float,
    sample_rate: float,
    steps: int,
    alphas: Iterable[float] = DEFAULT_ALPHAS,
) -> dict[float, float]:
    """Compose RDP across `steps` independent applications of sub-sampled Gaussian."""
    out: dict[float, float] = {}
    for alpha in alphas:
        per_step = _rdp_subsampled_gaussian(alpha, sample_rate, noise_multiplier)
        out[alpha] = per_step * steps
    return out


def rdp_to_eps(rdp: dict[float, float], delta: float) -> tuple[float, float]:
    """Convert per-alpha RDP to (eps, optimal_alpha) via the standard bound."""
    if delta <= 0 or delta >= 1:
        raise ValueError("delta must lie in (0, 1)")
    best_eps = math.inf
    best_alpha = 0.0
    for alpha, r in rdp.items():
        if alpha <= 1:
            continue
        eps = r + math.log(1.0 / delta) / (alpha - 1.0)
        if eps < best_eps:
            best_eps = eps
            best_alpha = alpha
    return float(best_eps), float(best_alpha)


def epsilon_gaussian(
    noise_multiplier: float,
    sample_rate: float,
    steps: int,
    delta: float,
) -> float:
    """One-shot helper: epsilon for sub-sampled Gaussian after `steps` rounds."""
    rdp = rdp_for_gaussian(noise_multiplier, sample_rate, steps)
    eps, _ = rdp_to_eps(rdp, delta)
    return eps


def epsilon_laplace(
    noise_multiplier: float,
    sample_rate: float,
    steps: int,
) -> float:
    """Pure-DP epsilon for sub-sampled Laplace via basic composition + amplification."""
    if noise_multiplier <= 0:
        return math.inf
    eps_per_step = 1.0 / noise_multiplier
    if 0.0 < sample_rate < 1.0:
        eps_per_step = math.log1p(sample_rate * (math.exp(eps_per_step) - 1.0))
    return float(eps_per_step * steps)


def epsilon_for_mechanism(
    kind: str,
    noise_multiplier: float,
    sample_rate: float,
    steps: int,
    delta: float,
) -> float:
    if kind == "gaussian":
        return epsilon_gaussian(noise_multiplier, sample_rate, steps, delta)
    if kind == "laplace":
        return epsilon_laplace(noise_multiplier, sample_rate, steps)
    raise ValueError(f"unknown mechanism kind: {kind!r}")


__all__ = [
    "DEFAULT_ALPHAS",
    "epsilon_for_mechanism",
    "epsilon_gaussian",
    "epsilon_laplace",
    "rdp_for_gaussian",
    "rdp_to_eps",
]
