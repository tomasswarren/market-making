"""Calibracao dos parametros do motor Avellaneda-Stoikov/GLFT a partir do
mercado simulado -- Passo 4 do projeto: comparar o motor "naive" (chute a
priori, nao calibrado) contra o motor calibrado com sigma, A e k estimados dos
dados (Passos 1-3), em vez de assumidos.

Todos os parametros de ASParams seguem a convencao de T=1 dia (ver
strategy/avellaneda_stoikov.py) -- as funcoes abaixo convertem as grandezas
medidas no simulador (por segundo) para a escala diaria.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import statsmodels.api as sm

from mm_acoes.data.simulator import Quote, SimulatedTrade
from mm_acoes.pricing.spread_decomposition import mid_array_at
from mm_acoes.strategy.avellaneda_stoikov import ASParams


def estimate_sigma_from_mid(quotes: Sequence[Quote], window_seconds: float,
                             seconds_per_day: float) -> float:
    """Vol diaria equivalente do mid, a partir de retornos amostrados em janelas
    de `window_seconds` (mesma janela de bucket usada no lambda de Kyle, para
    que a calibracao dos passos 1-3 seja internamente consistente) e escalados
    para a unidade de um dia via raiz do tempo."""
    if len(quotes) < 2:
        raise ValueError("quotes insuficientes para estimar sigma")
    t_start = quotes[0].timestamp
    t_end = quotes[-1].timestamp
    sample_ts = np.arange(t_start, t_end, window_seconds)
    if len(sample_ts) < 3:
        raise ValueError("amostra insuficiente para estimar sigma nessa janela")
    mids = mid_array_at(quotes, sample_ts)
    log_returns = np.diff(np.log(mids))
    sigma_window = float(np.std(log_returns))
    sigma_daily_relative = sigma_window * np.sqrt(seconds_per_day / window_seconds)
    mean_price = float(np.mean(mids))
    return sigma_daily_relative * mean_price  # converte retorno relativo -> unidades de preco


def observed_fill_curve(trades: Sequence[SimulatedTrade], seconds_per_day: float,
                         n_bins: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Curva empirica (delta, taxa de chegada por dia) usada como proxy para
    calibrar a forma exponencial lambda(delta)=A*exp(-k*delta) do GLFT.

    Para cada trade, delta = |preco execucao - mid antes| e a distancia da
    cotacao vigente que o agressor efetivamente cruzou. Ressalva importante
    (ver Fase 5 do livro): no simulador, agressores sempre cruzam EXATAMENTE a
    cotacao vigente -- nunca posicionam ordens a varias distancias do mid como
    aconteceria contra um livro de ofertas real com profundidade. A variacao de
    delta que existe vem quase toda da diferenca de spread entre regimes
    (normal vs. toxico), o que introduz um confundimento conhecido: regime
    toxico tem AMBOS spread mais largo e taxa de chegada mais alta, o oposto do
    que a forma funcional lambda(delta) pressupoe (ceteris paribus). Isso pode
    fazer a regressao log-linear produzir k com sinal invertido -- documentado
    e tratado em `calibrate_as_params` (fallback para o k naive nesse caso).
    """
    if not trades:
        return np.array([]), np.array([])
    deltas = np.array([abs(t.price - t.mid_before) for t in trades])
    t_span_days = (trades[-1].timestamp - trades[0].timestamp) / seconds_per_day
    t_span_days = max(t_span_days, 1e-9)

    lo, hi = deltas.min(), deltas.max()
    if hi <= lo:
        return np.array([lo]), np.array([len(trades) / t_span_days])

    edges = np.linspace(lo, hi, n_bins + 1)
    bin_idx = np.clip(np.digitize(deltas, edges[1:-1], right=True), 0, n_bins - 1)
    delta_mid = 0.5 * (edges[:-1] + edges[1:])
    rate = np.array([np.sum(bin_idx == b) / t_span_days for b in range(n_bins)])
    return delta_mid, rate


def estimate_order_arrival_intensity(delta: np.ndarray, rate: np.ndarray) -> Tuple[float, float, float]:
    """Ajusta rate(delta) = A * exp(-k*delta) via regressao log-linear
    ln(rate) = ln(A) - k*delta. Retorna (A, k, r_squared).

    So usa bins com rate > 0 (log indefinido em zero). Se restarem menos de 2
    pontos, nao ha o que ajustar -- ver `calibrate_as_params` para o fallback.
    """
    mask = rate > 0
    x = np.asarray(delta)[mask]
    y = np.log(np.asarray(rate)[mask])
    if len(x) < 2:
        raise ValueError("pontos insuficientes (rate>0) para ajustar a curva de intensidade")
    design = sm.add_constant(x)
    fit = sm.OLS(y, design).fit()
    ln_A, neg_k = fit.params
    return float(np.exp(ln_A)), float(-neg_k), float(fit.rsquared)


@dataclass(frozen=True)
class CalibratedParams:
    naive: ASParams
    calibrated: ASParams
    k_fallback_used: bool   # True se a regressao de k produziu sinal invertido (ver observed_fill_curve)


def calibrate_as_params(simulation, naive: ASParams, gamma: float,
                         window_seconds: float = 60.0,
                         regime: Optional[str] = None) -> CalibratedParams:
    """Calibra sigma, A e k a partir de uma SimulationResult; gamma continua
    assumido (nao e identificavel so a partir do fluxo de mercado observado --
    exigiria observar as escolhas de risco do proprio dealer, ressalva
    discutida na Fase 5)."""
    params = simulation.params
    trades = simulation.trades
    quotes = simulation.quotes
    if regime is not None:
        trades = [t for t in trades if t.regime == regime]
        quotes = [q for q in quotes if q.regime == regime]
        if len(quotes) < 2:
            quotes = simulation.quotes

    sigma = estimate_sigma_from_mid(quotes, window_seconds, params.seconds_per_day)

    delta, rate = observed_fill_curve(trades, params.seconds_per_day)
    k_fallback_used = False
    try:
        A, k, _ = estimate_order_arrival_intensity(delta, rate)
        if k <= 0:
            k_fallback_used = True
    except ValueError:
        k_fallback_used = True

    if k_fallback_used:
        k = naive.k
        A = float(len(trades)) / max((trades[-1].timestamp - trades[0].timestamp) / params.seconds_per_day, 1e-9) if trades else naive.A

    calibrated = ASParams(sigma=sigma, gamma=gamma, k=k, A=A, T=naive.T)
    return CalibratedParams(naive=naive, calibrated=calibrated, k_fallback_used=k_fallback_used)
