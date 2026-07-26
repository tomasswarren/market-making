"""Estimador empirico do parametro de impacto de preco de Kyle (1985): regressao
da variacao do mid contra o fluxo de ordem assinado acumulado na janela, no
espirito da metodologia de Hasbrouck (1991). Passo 2 do projeto.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm

from mm_acoes.data.simulator import Quote, SimulatedTrade, Side
from mm_acoes.pricing.spread_decomposition import mid_array_at


def _direction(side: Side) -> int:
    return 1 if side == "buy" else -1


def bucket_by_time(trades: Sequence[SimulatedTrade], quotes: Sequence[Quote],
                    window_seconds: float, labels: Optional[Sequence[Side]] = None) -> pd.DataFrame:
    """Agrega trades em janelas de tempo fixas: fluxo assinado (soma de
    sinal*size) e variacao do mid (mid no fim da janela - mid no inicio).

    `labels` permite usar um rotulo de agressor diferente do ground truth (por
    exemplo, a saida do Lee-Ready) -- default (`None`) usa `trade.aggressor_side`
    (a verdade do simulador).
    """
    if not trades:
        return pd.DataFrame(columns=["window_start", "signed_flow", "price_change", "regime"])

    if labels is None:
        labels = [t.aggressor_side for t in trades]

    bucket_ids = np.array([int(t.timestamp // window_seconds) for t in trades])
    signed_contrib = np.array([_direction(lbl) * t.size for lbl, t in zip(labels, trades)])
    regimes = [t.regime for t in trades]

    df = pd.DataFrame({"bucket": bucket_ids, "signed_flow": signed_contrib, "regime": regimes})
    grouped = df.groupby("bucket").agg(
        signed_flow=("signed_flow", "sum"),
        regime=("regime", lambda s: s.value_counts().idxmax()),  # regime majoritario da janela
    ).reset_index()

    window_start_ts = grouped["bucket"].to_numpy() * window_seconds
    window_end_ts = window_start_ts + window_seconds
    mid_start = mid_array_at(quotes, window_start_ts)
    mid_end = mid_array_at(quotes, window_end_ts)

    grouped["window_start"] = window_start_ts
    grouped["price_change"] = mid_end - mid_start
    return grouped[["window_start", "signed_flow", "price_change", "regime"]]


@dataclass(frozen=True)
class KyleLambdaResult:
    lambda_hat: float
    se: float
    t_stat: float
    r_squared: float
    n_obs: int


def estimate_kyle_lambda(price_change: np.ndarray, signed_flow: np.ndarray) -> KyleLambdaResult:
    """OLS sem intercepto: dP_t = lambda * flow_t + eps_t (Kyle 1985 / Hasbrouck 1991).

    Sem intercepto de proposito: a teoria nao preve deriva de preco na ausencia
    de fluxo assinado -- ver discussao na Fase 3 do livro.
    """
    x = np.asarray(signed_flow, dtype=float)
    y = np.asarray(price_change, dtype=float)
    fit = sm.OLS(y, x).fit()
    return KyleLambdaResult(
        lambda_hat=float(fit.params[0]),
        se=float(fit.bse[0]),
        t_stat=float(fit.tvalues[0]),
        r_squared=float(fit.rsquared),
        n_obs=int(fit.nobs),
    )


def estimate_lambda_by_regime(trades: Sequence[SimulatedTrade], quotes: Sequence[Quote],
                               window_seconds: float,
                               labels: Optional[Sequence[Side]] = None,
                               min_obs: int = 10) -> Dict[str, KyleLambdaResult]:
    """Roda estimate_kyle_lambda separadamente para janelas cujo regime
    majoritario e 'normal' vs. 'toxic' -- o experimento natural da Fase 3.

    `labels=None` usa o ground truth do simulador; passar a saida do
    `classify_lee_ready` mostra como o erro de classificacao propaga para o
    lambda estimado.
    """
    buckets = bucket_by_time(trades, quotes, window_seconds, labels=labels)
    results: Dict[str, KyleLambdaResult] = {}
    for regime_name, group in buckets.groupby("regime"):
        if len(group) < min_obs:
            continue
        results[regime_name] = estimate_kyle_lambda(
            group["price_change"].to_numpy(), group["signed_flow"].to_numpy()
        )
    return results
