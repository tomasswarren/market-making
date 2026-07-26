from __future__ import annotations

from mm_acoes.data.persistence import load_simulation, save_simulation
from mm_acoes.data.simulator import MarketParams, simulate_market

SMALL_PARAMS = MarketParams(seconds_per_day=1800, n_days=3, dt=1.0)


def test_save_and_load_roundtrip(tmp_path):
    result = simulate_market(SMALL_PARAMS, seed=1)
    save_simulation(result, tmp_path / "run1")
    loaded = load_simulation(tmp_path / "run1")

    assert len(loaded.trades) == len(result.trades)
    assert len(loaded.quotes) == len(result.quotes)
    assert len(loaded.fundamental) == len(result.fundamental)

    for original, restored in zip(result.trades[:20], loaded.trades[:20]):
        assert restored.timestamp == original.timestamp
        assert restored.price == original.price
        assert restored.aggressor_side == original.aggressor_side
        assert restored.trader_type == original.trader_type
        assert restored.regime == original.regime

    assert loaded.params.s0 == result.params.s0
    assert loaded.params.tick_size == result.params.tick_size
    assert loaded.params.n_days == result.params.n_days
    assert loaded.params.regimes.keys() == result.params.regimes.keys()
    assert loaded.params.regimes["toxic"].signal_precision == result.params.regimes["toxic"].signal_precision


def test_load_reproduces_same_downstream_computation(tmp_path):
    result = simulate_market(SMALL_PARAMS, seed=2)
    save_simulation(result, tmp_path / "run2")
    loaded = load_simulation(tmp_path / "run2")

    original_prices = [t.price for t in result.trades]
    loaded_prices = [t.price for t in loaded.trades]
    assert original_prices == loaded_prices
