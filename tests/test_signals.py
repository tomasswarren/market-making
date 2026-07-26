from __future__ import annotations

import numpy as np
import pytest

from mm_acoes.data.signals import (
    SignalPrecisionDistribution,
    aggregate_info_tilt,
    draw_order_size,
    fundamental_step,
)


def test_precision_distribution_sample_mean_matches_analytic_mean():
    dist = SignalPrecisionDistribution(alpha=2.0, beta=4.0, lo=0.5, hi=1.0)
    rng = np.random.default_rng(1)
    samples = dist.sample(rng, n=200_000)
    assert samples.mean() == pytest.approx(dist.mean(), abs=0.01)
    assert samples.min() >= 0.5 and samples.max() <= 1.0


def test_quantile_matches_empirical_distribution():
    dist = SignalPrecisionDistribution(alpha=2.0, beta=4.0)
    rng = np.random.default_rng(3)
    samples = dist.sample(rng, n=200_000)
    q75_theoretical = dist.quantile(0.75)
    q75_empirical = np.quantile(samples, 0.75)
    assert q75_theoretical == pytest.approx(q75_empirical, abs=0.01)


def test_toxic_distribution_has_higher_mean_than_normal():
    normal = SignalPrecisionDistribution(alpha=2.0, beta=4.0)
    toxic = SignalPrecisionDistribution(alpha=4.0, beta=2.0)
    assert toxic.mean() > normal.mean()


def test_draw_order_size_increases_with_precision():
    rng = np.random.default_rng(2)
    low = [draw_order_size(100.0, precision=0.5, kappa=0.6, rng=rng) for _ in range(5000)]
    high = [draw_order_size(100.0, precision=1.0, kappa=0.6, rng=rng) for _ in range(5000)]
    assert np.mean(high) > np.mean(low)


def test_aggregate_info_tilt_favors_buy_when_fundamental_above_mid():
    tilt_up = aggregate_info_tilt(f_t=10.1, m_t=10.0, precision_mean=0.7, scale=0.05)
    tilt_down = aggregate_info_tilt(f_t=9.9, m_t=10.0, precision_mean=0.7, scale=0.05)
    tilt_flat = aggregate_info_tilt(f_t=10.0, m_t=10.0, precision_mean=0.7, scale=0.05)

    assert tilt_up > 1.0
    assert tilt_down < 1.0
    assert tilt_flat == pytest.approx(1.0)


def test_aggregate_info_tilt_stronger_with_higher_precision_mean():
    weak = aggregate_info_tilt(f_t=10.1, m_t=10.0, precision_mean=0.55, scale=0.05)
    strong = aggregate_info_tilt(f_t=10.1, m_t=10.0, precision_mean=0.95, scale=0.05)
    assert strong > weak > 1.0


def test_fundamental_step_reproducible_with_seed():
    rng1 = np.random.default_rng(5)
    rng2 = np.random.default_rng(5)
    f1 = fundamental_step(10.0, sigma_step=0.001, jump_rate_per_step=0.01, jump_vol=0.02, dt=1.0, rng=rng1)
    f2 = fundamental_step(10.0, sigma_step=0.001, jump_rate_per_step=0.01, jump_vol=0.02, dt=1.0, rng=rng2)
    assert f1 == f2


def test_fundamental_step_jumps_add_extra_variance():
    def simulate_returns(jump_rate, seed):
        rng = np.random.default_rng(seed)
        f = 10.0
        returns = []
        for _ in range(2000):
            new_f = fundamental_step(f, sigma_step=0.0005, jump_rate_per_step=jump_rate,
                                      jump_vol=0.03, dt=1.0, rng=rng)
            returns.append(np.log(new_f / f))
            f = new_f
        return np.array(returns)

    no_jump = simulate_returns(jump_rate=0.0, seed=9)
    with_jump = simulate_returns(jump_rate=0.05, seed=9)
    assert np.var(with_jump) > np.var(no_jump)
