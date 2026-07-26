from __future__ import annotations

from mm_acoes.data.simulator import MarketParams, Quote, SimulatedTrade, simulate_market
from mm_acoes.data.trade_classification import (
    classify_lee_ready,
    confusion_matrix,
    misclassification_by_group,
    misclassification_rate,
    prevailing_quote_at,
)


def _quote(ts, mid, half_spread=0.05, regime="normal", publish_ts=None):
    return Quote(timestamp=ts, publish_timestamp=ts if publish_ts is None else publish_ts,
                 day=0, bid=mid - half_spread, ask=mid + half_spread, mid=mid, regime=regime)


def _trade(ts, price):
    return SimulatedTrade(
        timestamp=ts, day=0, price=price, size=100.0, aggressor_side="buy",
        trader_type="noise", regime="normal", mid_before=price, mid_after=price,
        fundamental_at_trade=price, signal_precision=0.5, mispricing_aligned=False,
        order_id=0, level_reached=0,
    )


def test_prevailing_quote_at_returns_last_quote_before_timestamp():
    quotes = [_quote(0, 10.0), _quote(5, 10.1), _quote(10, 10.2)]
    q = prevailing_quote_at(quotes, timestamp=7)
    assert q.mid == 10.1


def test_prevailing_quote_at_uses_publish_timestamp_not_true_timestamp():
    # a quote em ts=5 (preco 10.1) so fica publicamente visivel em
    # publish_ts=20 -- um observador em ts=7 ainda so tem a quote anterior
    # (ts=0, preco 10.0), mesmo o book "de verdade" ja tendo mudado em ts=5.
    quotes = [_quote(0, 10.0), _quote(5, 10.1, publish_ts=20.0), _quote(25, 10.2, publish_ts=26.0)]
    q = prevailing_quote_at(quotes, timestamp=7)
    assert q.mid == 10.0


def test_quote_rule_price_above_mid_is_buy():
    quotes = [_quote(0, 10.0)]
    trades = [_trade(1, 10.05)]
    labels = classify_lee_ready(trades, quotes)
    assert labels == ["buy"]


def test_quote_rule_price_below_mid_is_sell():
    quotes = [_quote(0, 10.0)]
    trades = [_trade(1, 9.95)]
    labels = classify_lee_ready(trades, quotes)
    assert labels == ["sell"]


def test_tick_test_uptick_at_mid_is_buy():
    quotes = [_quote(0, 10.0)]
    trades = [_trade(1, 9.90), _trade(2, 10.0)]  # segundo trade == mid, preco subiu vs anterior
    labels = classify_lee_ready(trades, quotes)
    assert labels == ["sell", "buy"]


def test_tick_test_downtick_at_mid_is_sell():
    quotes = [_quote(0, 10.0)]
    trades = [_trade(1, 10.10), _trade(2, 10.0)]  # preco desceu vs anterior
    labels = classify_lee_ready(trades, quotes)
    assert labels == ["buy", "sell"]


def test_zero_tick_propagates_last_label():
    quotes = [_quote(0, 10.0)]
    trades = [_trade(1, 9.90), _trade(2, 10.0), _trade(3, 10.0)]
    labels = classify_lee_ready(trades, quotes)
    assert labels == ["sell", "buy", "buy"]


def test_misclassification_rate_and_confusion_matrix():
    predicted = ["buy", "buy", "sell", "sell", "buy"]
    ground_truth = ["buy", "sell", "sell", "buy", "buy"]
    rate = misclassification_rate(predicted, ground_truth)
    assert rate == 2 / 5

    matrix = confusion_matrix(predicted, ground_truth)
    assert matrix["buy"]["buy"] == 2
    assert matrix["buy"]["sell"] == 1
    assert matrix["sell"]["sell"] == 1
    assert matrix["sell"]["buy"] == 1


def test_misclassification_by_group():
    predicted = ["buy", "sell", "buy", "sell"]
    ground_truth = ["buy", "buy", "buy", "sell"]
    groups = ["normal", "normal", "toxic", "toxic"]
    result = misclassification_by_group(predicted, ground_truth, groups)
    assert result["normal"] == 0.5
    assert result["toxic"] == 0.0


def test_lee_ready_on_simulator_output_is_plausible_and_imperfect():
    params = MarketParams(seconds_per_day=3600, n_days=10)
    result = simulate_market(params, seed=99)
    predicted = classify_lee_ready(result.trades, result.quotes)
    ground_truth = [t.aggressor_side for t in result.trades]
    rate = misclassification_rate(predicted, ground_truth)
    # o algoritmo deve ser util (bem melhor que 50/50) mas nao perfeito
    assert 0.0 < rate < 0.4


def test_additional_lag_does_not_reduce_misclassification_rate():
    params = MarketParams(seconds_per_day=3600, n_days=10)
    result = simulate_market(params, seed=99)
    ground_truth = [t.aggressor_side for t in result.trades]

    rate_no_extra_lag = misclassification_rate(
        classify_lee_ready(result.trades, result.quotes, lag_seconds=0.0), ground_truth)
    rate_more_lag = misclassification_rate(
        classify_lee_ready(result.trades, result.quotes, lag_seconds=2.0), ground_truth)

    assert rate_more_lag >= rate_no_extra_lag
