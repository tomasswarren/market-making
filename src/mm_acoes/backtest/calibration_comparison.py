"""Comparacao naive vs. calibrado do motor AS/GLFT via Monte Carlo walk-forward:
calibra os parametros so com dias ANTERIORES ao dia testado (nunca vaza
informacao do dia futuro), roda o backtest com os dois conjuntos de parametros
e acumula o P&L de cada um -- Passo 4 do projeto.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from mm_acoes.data.simulator import SimulationResult
from mm_acoes.strategy.avellaneda_stoikov import ASParams
from mm_acoes.strategy.calibration import calibrate_as_params
from mm_acoes.backtest.synthetic_backtest import run_as_backtest


@dataclass(frozen=True)
class ComparisonResult:
    naive_pnls: np.ndarray
    calibrated_pnls: np.ndarray
    days_tested: np.ndarray


def _slice_days(simulation: SimulationResult, days: Iterable[int]) -> SimulationResult:
    day_set = set(days)
    trades = [t for t in simulation.trades if t.day in day_set]
    quotes = [q for q in simulation.quotes if q.day in day_set]
    fundamental = [f for f in simulation.fundamental if f[1] in day_set]
    return SimulationResult(trades=trades, quotes=quotes, fundamental=fundamental, params=simulation.params)


def compare_naive_vs_calibrated(simulation: SimulationResult, naive: ASParams, gamma: float,
                                 min_calibration_days: int = 5,
                                 quote_size: float = 100.0,
                                 window_seconds: float = 60.0) -> ComparisonResult:
    """Para cada dia `i >= min_calibration_days`: calibra sigma/A/k usando so os
    dias `[0, i)` (walk-forward -- nunca usa dado do dia testado ou futuro),
    roda o backtest do dia `i` com os parametros naive E calibrados, acumula o
    P&L (transacao + mark-to-market residual) de cada um.

    Nao assume de antemao que o calibrado bate o naive -- isso e o que o
    experimento existe para descobrir (ver Achado da Fase 5).
    """
    n_days = simulation.params.n_days
    naive_pnls = []
    calibrated_pnls = []
    days_tested = []

    for day in range(min_calibration_days, n_days):
        history = _slice_days(simulation, range(0, day))
        test_day = _slice_days(simulation, [day])
        if not history.trades or not test_day.trades:
            continue

        calibrated_params = calibrate_as_params(
            history, naive, gamma=gamma, window_seconds=window_seconds
        ).calibrated

        naive_result = run_as_backtest(test_day, naive, quote_size=quote_size)
        calibrated_result = run_as_backtest(test_day, calibrated_params, quote_size=quote_size)

        naive_pnls.append(naive_result.total_pnl)
        calibrated_pnls.append(calibrated_result.total_pnl)
        days_tested.append(day)

    return ComparisonResult(
        naive_pnls=np.array(naive_pnls), calibrated_pnls=np.array(calibrated_pnls),
        days_tested=np.array(days_tested),
    )
