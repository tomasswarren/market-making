from __future__ import annotations

import math

import numpy as np
import pytest

from mm_acoes.backtest.statistics import (
    calmar_ratio,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
    summarize,
)


def test_sharpe_ratio_matches_manual_calculation():
    pnl = np.array([1.0, -1.0, 2.0, -2.0, 3.0])
    expected = np.mean(pnl) / np.std(pnl, ddof=1)
    assert sharpe_ratio(pnl, annualization_factor=1.0) == pytest.approx(expected)


def test_sharpe_ratio_zero_std_returns_zero():
    pnl = np.array([5.0, 5.0, 5.0])
    assert sharpe_ratio(pnl) == 0.0


def test_sharpe_ratio_annualization_scales_by_sqrt_factor():
    pnl = np.array([1.0, -1.0, 2.0, -2.0, 3.0])
    base = sharpe_ratio(pnl, annualization_factor=1.0)
    annualized = sharpe_ratio(pnl, annualization_factor=252.0)
    assert annualized == pytest.approx(base * math.sqrt(252.0))


def test_sortino_ratio_matches_manual_calculation():
    pnl = np.array([1.0, -1.0, 2.0, -3.0, 0.5])
    target = 0.0
    downside = pnl[pnl < target] - target
    downside_dev = math.sqrt(np.mean(downside ** 2))
    expected = np.mean(pnl - target) / downside_dev
    assert sortino_ratio(pnl, target=target, annualization_factor=1.0) == pytest.approx(expected)


def test_sortino_ratio_no_downside_positive_mean_is_inf():
    pnl = np.array([1.0, 2.0, 3.0])
    assert math.isinf(sortino_ratio(pnl))


def test_sortino_ratio_ignores_upside_volatility():
    # dois cenarios com o mesmo downside mas upside diferente -- sortino
    # deve mudar (media muda), mas a logica de downside_dev deve ser igual
    pnl_a = np.array([-1.0, -1.0, 1.0, 1.0])
    pnl_b = np.array([-1.0, -1.0, 100.0, 100.0])
    assert sortino_ratio(pnl_b) > sortino_ratio(pnl_a)


def test_max_drawdown_known_path():
    pnl = np.array([10.0, -5.0, -20.0, 30.0, -10.0])
    # cumulativo: 10, 5, -15, 15, 5 | maximo corrente: 10,10,10,15,15
    # drawdown: 0, 5, 25, 0, 10 -> maximo = 25
    assert max_drawdown(pnl) == pytest.approx(25.0)


def test_max_drawdown_monotonically_increasing_pnl_is_zero():
    pnl = np.array([1.0, 2.0, 3.0, 4.0])
    assert max_drawdown(pnl) == pytest.approx(0.0)


def test_calmar_ratio_matches_manual_calculation():
    pnl = np.array([10.0, -5.0, -20.0, 30.0, -10.0])
    mdd = max_drawdown(pnl)
    expected = np.mean(pnl) * 1.0 / mdd
    assert calmar_ratio(pnl, annualization_factor=1.0) == pytest.approx(expected)


def test_calmar_ratio_zero_drawdown_positive_return_is_inf():
    pnl = np.array([1.0, 1.0, 1.0])
    assert math.isinf(calmar_ratio(pnl))


def test_calmar_ratio_zero_drawdown_nonpositive_return_is_zero():
    pnl = np.array([0.0, 0.0, 0.0])
    assert calmar_ratio(pnl) == 0.0


def test_summarize_returns_consistent_fields():
    pnl = np.array([10.0, -5.0, -20.0, 30.0, -10.0])
    s = summarize(pnl, annualization_factor=1.0)
    assert s.total_pnl == pytest.approx(np.sum(pnl))
    assert s.mean_daily_pnl == pytest.approx(np.mean(pnl))
    assert s.sharpe == pytest.approx(sharpe_ratio(pnl, annualization_factor=1.0))
    assert s.max_drawdown == pytest.approx(max_drawdown(pnl))
    assert s.calmar == pytest.approx(calmar_ratio(pnl, annualization_factor=1.0))
