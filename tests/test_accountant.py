"""Unit tests for the RDP / Gaussian DP accountant."""
from __future__ import annotations

import math

import pytest

from app.accountant import (
    epsilon_for_mechanism,
    epsilon_gaussian,
    epsilon_laplace,
    rdp_for_gaussian,
    rdp_to_eps,
)


def test_gaussian_epsilon_monotone_in_steps():
    eps1 = epsilon_gaussian(noise_multiplier=2.0, sample_rate=0.01, steps=10, delta=1e-7)
    eps2 = epsilon_gaussian(noise_multiplier=2.0, sample_rate=0.01, steps=100, delta=1e-7)
    assert eps2 > eps1 > 0


def test_gaussian_epsilon_monotone_in_noise():
    eps_low_noise = epsilon_gaussian(noise_multiplier=0.5, sample_rate=0.1, steps=10, delta=1e-7)
    eps_high_noise = epsilon_gaussian(noise_multiplier=5.0, sample_rate=0.1, steps=10, delta=1e-7)
    assert eps_low_noise > eps_high_noise


def test_subsampling_reduces_epsilon():
    eps_full = epsilon_gaussian(noise_multiplier=1.0, sample_rate=1.0, steps=10, delta=1e-7)
    eps_sub = epsilon_gaussian(noise_multiplier=1.0, sample_rate=0.01, steps=10, delta=1e-7)
    assert eps_sub < eps_full


def test_rdp_to_eps_picks_a_finite_alpha():
    rdp = rdp_for_gaussian(noise_multiplier=2.0, sample_rate=0.1, steps=50)
    eps, alpha = rdp_to_eps(rdp, delta=1e-6)
    assert eps > 0 and math.isfinite(eps)
    assert alpha > 1


def test_laplace_basic_composition():
    eps = epsilon_laplace(noise_multiplier=10.0, sample_rate=1.0, steps=5)
    assert eps == pytest.approx(0.5, rel=1e-9)


def test_laplace_subsampling_reduces():
    eps_full = epsilon_laplace(noise_multiplier=10.0, sample_rate=1.0, steps=5)
    eps_sub = epsilon_laplace(noise_multiplier=10.0, sample_rate=0.1, steps=5)
    assert eps_sub < eps_full


def test_dispatch_unknown_kind_raises():
    with pytest.raises(ValueError, match="unknown mechanism"):
        epsilon_for_mechanism(
            kind="exponential", noise_multiplier=1.0, sample_rate=1.0, steps=1, delta=1e-7
        )


def test_invalid_delta_raises():
    rdp = rdp_for_gaussian(noise_multiplier=1.0, sample_rate=1.0, steps=1)
    with pytest.raises(ValueError):
        rdp_to_eps(rdp, delta=0.0)
    with pytest.raises(ValueError):
        rdp_to_eps(rdp, delta=1.0)
