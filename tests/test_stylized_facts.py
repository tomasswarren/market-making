from __future__ import annotations

import numpy as np
import pytest

from mm_acoes.data.simulator import MarketParams, simulate_market
from mm_acoes.diagnostics.stylized_facts import (
    excess_kurtosis,
    impact_concavity_slope,
    impact_vs_size,
    order_flow_sign_acf,
    volatility_clustering_acf,
)
from mm_acoes.pricing.spread_decomposition import mid_array_at

PARAMS = MarketParams(seconds_per_day=3600, n_days=20)


@pytest.fixture(scope="module")
def simulation():
    return simulate_market(PARAMS, seed=101)


@pytest.fixture(scope="module")
def bucketed_returns(simulation):
    quotes = simulation.quotes
    t_start, t_end = quotes[0].timestamp, quotes[-1].timestamp
    sample_ts = np.arange(t_start, t_end, 10.0)
    mids = mid_array_at(quotes, sample_ts)
    return np.diff(np.log(mids))


def test_excess_kurtosis_is_positive_fat_tails(bucketed_returns):
    k = excess_kurtosis(bucketed_returns)
    assert k > 0.0


def test_volatility_clustering_acf_positive_at_short_lags(bucketed_returns):
    abs_returns = np.abs(bucketed_returns)
    acf = volatility_clustering_acf(abs_returns, max_lag=10)
    assert np.mean(acf[:3]) > 0.0


def test_order_flow_sign_acf_positive_at_short_lags(simulation):
    signs = [1 if t.aggressor_side == "buy" else -1 for t in simulation.trades]
    acf = order_flow_sign_acf(signs, max_lag=20)
    assert np.mean(acf[:5]) > 0.0


def test_impact_vs_size_is_concave(simulation):
    sizes, impacts = impact_vs_size(simulation.trades)
    assert len(sizes) > 100
    slope, r_squared = impact_concavity_slope(sizes, impacts)
    assert 0.0 < slope < 1.0
    assert r_squared > 0.0


def test_impact_vs_size_returns_positive_arrays(simulation):
    sizes, impacts = impact_vs_size(simulation.trades)
    assert np.all(sizes > 0)
    assert np.all(impacts > 0)
