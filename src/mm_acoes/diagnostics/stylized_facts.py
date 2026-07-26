"""Validacao EXTERNA do simulador contra fatos estilizados documentados na
literatura empirica de microestrutura -- NAO contra as proprias formulas do
gerador (essa e a diferenca central em relacao ao design antigo, ver
`data/simulator.py`). Se o motor LOB+Hawkes tem aderencia real a mercados de
verdade, essas propriedades devem emergir sem terem sido escritas a mao:

- caudas gordas nos retornos (Cont 2001);
- clustering de volatilidade -- autocorrelacao de |retorno| positiva e
  persistente (Ding-Granger-Engle 1993, Cont 2001);
- memoria longa do sinal de fluxo de ordens (Lillo & Farmer 2004, Bouchaud
  et al.);
- impacto de preco concavo em funcao do tamanho da ordem -- "lei da raiz
  quadrada" (Almgren et al. 2005, Bouchaud et al.).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import statsmodels.api as sm
from scipy import stats

from mm_acoes.data.simulator import SimulatedTrade


def excess_kurtosis(returns: np.ndarray) -> float:
    """Kurtose excedente (convencao Fisher, normal=0). Retornos financeiros
    reais tem caudas muito mais gordas que a normal -- excess kurtosis > 0,
    tipicamente bem acima de 0."""
    return float(stats.kurtosis(np.asarray(returns), fisher=True, bias=False))


def _autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    var = np.dot(x, x) / n
    if var <= 1e-15:
        return np.zeros(max_lag)
    return np.array([np.dot(x[:n - lag], x[lag:]) / (n * var) for lag in range(1, max_lag + 1)])


def volatility_clustering_acf(abs_returns: np.ndarray, max_lag: int = 20) -> np.ndarray:
    """Autocorrelacao de |retorno| em lags 1..max_lag. Positiva e decaindo
    devagar (nao caindo a zero de imediato) e a assinatura de clustering de
    volatilidade -- periodos de alta vol tendem a ser seguidos por mais alta
    vol."""
    return _autocorrelation(abs_returns, max_lag)


def order_flow_sign_acf(signed_directions: Sequence[int], max_lag: int = 20) -> np.ndarray:
    """Autocorrelacao do sinal do fluxo de ordens (+1 compra / -1 venda) --
    positiva e persistente em lags curtos e o fato estilizado de Lillo &
    Farmer (2004): o fluxo de ordens tem memoria longa (ordens grandes se
    particionam em varias menores, ou traders reagem uns aos outros)."""
    return _autocorrelation(np.asarray(signed_directions, dtype=float), max_lag)


def impact_vs_size(trades: Sequence[SimulatedTrade]) -> Tuple[np.ndarray, np.ndarray]:
    """Agrega fills que compartilham `order_id` (uma ordem que andou varios
    niveis do book) em (tamanho total, |impacto|) -- |mid depois do ultimo
    fill - mid antes do primeiro fill|. Isto usa o impacto IMEDIATO e local
    da propria ordem (via mid_before/mid_after gravados pelo simulador), nao
    um horizonte de tempo fixo -- a base para testar a concavidade
    impacto-vs-tamanho."""
    orders: Dict[int, List[SimulatedTrade]] = {}
    for t in trades:
        orders.setdefault(t.order_id, []).append(t)

    sizes: List[float] = []
    impacts: List[float] = []
    for fills in orders.values():
        fills_sorted = sorted(fills, key=lambda f: f.level_reached)
        total_size = sum(f.size for f in fills_sorted)
        mid_before = fills_sorted[0].mid_before
        mid_after = fills_sorted[-1].mid_after
        impact = abs(mid_after - mid_before)
        if total_size > 0 and impact > 0:
            sizes.append(total_size)
            impacts.append(impact)

    return np.array(sizes), np.array(impacts)


def impact_concavity_slope(sizes: np.ndarray, impacts: np.ndarray) -> Tuple[float, float]:
    """Inclinacao da regressao log(impacto) ~ log(tamanho): < 1 indica
    impacto concavo (consistente com a lei da raiz quadrada), = 1 seria
    linear, > 1 seria convexo (nao esperado num livro de ofertas real).
    Retorna (slope, r_squared)."""
    mask = (sizes > 0) & (impacts > 0)
    log_size = np.log(sizes[mask])
    log_impact = np.log(impacts[mask])
    design = sm.add_constant(log_size)
    fit = sm.OLS(log_impact, design).fit()
    return float(fit.params[1]), float(fit.rsquared)
