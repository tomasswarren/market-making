"""Decomposicao do spread efetivo em realized spread (o que o dealer efetivamente
embolsa) e price impact (o que perde para selecao adversa) -- convencao padrao de
microestrutura empirica (Hasbrouck), usada na Fase 4 para revisitar empiricamente
a decomposicao teorica de tres partes de Ho-Stoll (1981) vista na Fase 0.

Ressalva declarada explicitamente (nao escondida): a decomposicao de Ho-Stoll tem
TRES componentes (custo de processamento, custo de inventario, selecao adversa),
mas so da para medir DUAS empiricamente so com dado de fluxo (realized spread e
price impact) -- isolar o custo de inventario exigiria observar o caminho do
inventario do proprio dealer, o que so acontece na Fase 5 (backtest), nao aqui.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from mm_acoes.data.simulator import Quote, SimulatedTrade


def mid_array_at(quotes: Sequence[Quote], timestamps: np.ndarray) -> np.ndarray:
    """Mid vigente (ultima quote <= timestamp) para um array de timestamps,
    vetorizado via busca binaria -- usado internamente para nao pagar custo
    O(n) por trade nas funcoes de decomposicao abaixo."""
    q_ts = np.array([q.timestamp for q in quotes])
    q_mid = np.array([q.mid for q in quotes])
    idx = np.searchsorted(q_ts, timestamps, side="right") - 1
    idx = np.clip(idx, 0, len(quotes) - 1)
    return q_mid[idx]


def mid_at(quotes: Sequence[Quote], timestamp: float) -> float:
    """Mid vigente na (ou imediatamente antes da) timestamp informada."""
    return float(mid_array_at(quotes, np.array([timestamp]))[0])


def _directions(trades: Sequence[SimulatedTrade]) -> np.ndarray:
    return np.array([1 if t.aggressor_side == "buy" else -1 for t in trades])


def _trade_timestamps(trades: Sequence[SimulatedTrade]) -> np.ndarray:
    return np.array([t.timestamp for t in trades])


def _trade_prices(trades: Sequence[SimulatedTrade]) -> np.ndarray:
    return np.array([t.price for t in trades])


def _mids_now(trades: Sequence[SimulatedTrade]) -> np.ndarray:
    """Mid contemporaneo ao trade. Usa `trade.mid_before` (gravado pelo proprio
    simulador) em vez de consultar `quotes` por timestamp: um trade informado
    causa uma NOVA quote gravada no MESMO timestamp (o mid ja movido por ele),
    entao uma busca por `mid_array_at(quotes, ts)` acabaria pegando o mid POS-
    trade -- o proprio impacto que o trade causou -- em vez do mid contra o
    qual ele de fato executou. `mid_before` e exatamente o mid pre-trade."""
    return np.array([t.mid_before for t in trades])


def effective_spread(trades: Sequence[SimulatedTrade], quotes: Sequence[Quote]) -> np.ndarray:
    """2*D*(price - mid_t), D=+1 compra/-1 venda (convencao Hasbrouck).

    `quotes` nao e usado aqui (mid_t vem de `trade.mid_before`) -- mantido na
    assinatura por simetria com `realized_spread`/`price_impact`, que precisam
    de `quotes` para olhar o mid FUTURO (t+horizonte).
    """
    return 2 * _directions(trades) * (_trade_prices(trades) - _mids_now(trades))


def realized_spread(trades: Sequence[SimulatedTrade], quotes: Sequence[Quote],
                     horizon_seconds: float) -> np.ndarray:
    """2*D*(price - mid_{t+h}) -- o que o dealer efetivamente guarda apos o horizonte h."""
    ts = _trade_timestamps(trades)
    mids_future = mid_array_at(quotes, ts + horizon_seconds)
    return 2 * _directions(trades) * (_trade_prices(trades) - mids_future)


def price_impact(trades: Sequence[SimulatedTrade], quotes: Sequence[Quote],
                  horizon_seconds: float) -> np.ndarray:
    """2*D*(mid_{t+h} - mid_t) -- o que se perde para selecao adversa."""
    ts = _trade_timestamps(trades)
    mids_future = mid_array_at(quotes, ts + horizon_seconds)
    return 2 * _directions(trades) * (mids_future - _mids_now(trades))


@dataclass(frozen=True)
class SpreadDecomposition:
    mean_effective_spread: float
    mean_realized_spread: float
    mean_price_impact: float
    n_trades: int


def decompose_spread(trades: Sequence[SimulatedTrade], quotes: Sequence[Quote],
                      horizon_seconds: float) -> SpreadDecomposition:
    eff = effective_spread(trades, quotes)
    real = realized_spread(trades, quotes, horizon_seconds)
    impact = price_impact(trades, quotes, horizon_seconds)
    return SpreadDecomposition(
        mean_effective_spread=float(np.mean(eff)) if len(eff) else float("nan"),
        mean_realized_spread=float(np.mean(real)) if len(real) else float("nan"),
        mean_price_impact=float(np.mean(impact)) if len(impact) else float("nan"),
        n_trades=len(trades),
    )


def decompose_by_group(trades: Sequence[SimulatedTrade], quotes: Sequence[Quote],
                        horizon_seconds: float, group_labels: Sequence[str]) -> Dict[str, SpreadDecomposition]:
    groups: Dict[str, List[int]] = {}
    for i, g in enumerate(group_labels):
        groups.setdefault(g, []).append(i)
    return {
        g: decompose_spread([trades[i] for i in idxs], quotes, horizon_seconds)
        for g, idxs in groups.items()
    }
