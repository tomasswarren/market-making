from __future__ import annotations

import numpy as np

from mm_acoes.data.simulator import MarketParams, Quote, RegimeSwitching, SimulatedTrade, simulate_market
from mm_acoes.pricing.kyle_lambda import bucket_by_time, estimate_kyle_lambda, estimate_lambda_by_regime


def _quote(ts, mid, regime="normal"):
    return Quote(timestamp=ts, publish_timestamp=ts, day=0, bid=mid - 0.05, ask=mid + 0.05, mid=mid, regime=regime)


def _trade(ts, side, size=100.0, regime="normal"):
    return SimulatedTrade(
        timestamp=ts, day=0, price=10.0, size=size, aggressor_side=side,
        trader_type="noise", regime=regime, mid_before=10.0, mid_after=10.0,
        fundamental_at_trade=10.0, signal_precision=0.5, mispricing_aligned=False,
        order_id=0, level_reached=0,
    )


def test_estimate_kyle_lambda_recovers_known_lambda_on_synthetic_ols_data():
    rng = np.random.default_rng(0)
    true_lambda = 0.0007
    n = 2000
    signed_flow = rng.normal(0, 500, size=n)
    noise = rng.normal(0, 0.01, size=n)
    price_change = true_lambda * signed_flow + noise

    result = estimate_kyle_lambda(price_change, signed_flow)
    assert abs(result.lambda_hat - true_lambda) < 3 * result.se
    assert result.n_obs == n


def test_bucket_by_time_aggregates_signed_flow_and_price_change():
    quotes = [_quote(0, 10.0), _quote(60, 10.0), _quote(120, 10.2)]
    trades = [
        _trade(5, "buy", size=100),
        _trade(10, "sell", size=40),
        _trade(65, "buy", size=200),
    ]
    buckets = bucket_by_time(trades, quotes, window_seconds=60)
    buckets = buckets.sort_values("window_start").reset_index(drop=True)

    assert buckets.loc[0, "window_start"] == 0
    assert buckets.loc[0, "signed_flow"] == 100 - 40
    assert abs(buckets.loc[0, "price_change"] - 0.0) < 1e-9

    assert buckets.loc[1, "window_start"] == 60
    assert buckets.loc[1, "signed_flow"] == 200
    assert abs(buckets.loc[1, "price_change"] - 0.2) < 1e-9


def test_estimate_lambda_by_regime_toxic_greater_than_normal_on_simulator_output():
    switching = RegimeSwitching(p_normal_to_toxic=2e-3, p_toxic_to_normal=5e-3,
                                 event_day_probability=0.0)
    params = MarketParams(seconds_per_day=3600, n_days=40, switching=switching)
    result = simulate_market(params, seed=41)
    lambdas = estimate_lambda_by_regime(result.trades, result.quotes, window_seconds=60, min_obs=5)
    assert "normal" in lambdas and "toxic" in lambdas
    assert lambdas["toxic"].lambda_hat > lambdas["normal"].lambda_hat


def test_lambda_hat_sign_is_positive_on_simulator_output():
    params = MarketParams(seconds_per_day=3600, n_days=10)
    result = simulate_market(params, seed=42)
    buckets = bucket_by_time(result.trades, result.quotes, window_seconds=60)
    reg = estimate_kyle_lambda(buckets["price_change"].to_numpy(), buckets["signed_flow"].to_numpy())
    assert reg.lambda_hat > 0
