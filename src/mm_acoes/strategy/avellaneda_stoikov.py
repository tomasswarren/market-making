"""Motor de cotacao Avellaneda-Stoikov (2008) / GLFT (Gueant-Lehalle-Fernandez-
Tapia, 2013): reservation price e spread otimo em funcao de inventario, aversao
a risco, volatilidade e intensidade de chegada de ordens.

Notacao (consistente com a Fase 0 do livro):
  s     -- mid observado
  q     -- inventario corrente do dealer (positivo = comprado)
  sigma -- volatilidade do mid, por unidade de tempo consistente com T
  gamma -- aversao a risco
  k     -- decaimento da intensidade de chegada de ordens, lambda(delta) = A*exp(-k*delta)
  A     -- intensidade base de chegada de ordens
  T     -- horizonte (fim da sessao/dia)
  t     -- instante corrente, 0 <= t <= T
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ASParams:
    sigma: float
    gamma: float
    k: float
    A: float
    T: float


def reservation_price(mid: float, q: float, params: ASParams, t: float) -> float:
    """r(s,q,t) = s - q*gamma*sigma^2*(T-t)  (Avellaneda-Stoikov 2008, eq. 4).

    Inventario positivo (q>0, dealer comprado) desloca a reserva PARA BAIXO do
    mid -- o dealer fica mais disposto a vender do que a comprar, exatamente o
    mecanismo de controle de inventario do modelo.
    """
    time_to_go = max(params.T - t, 0.0)
    return mid - q * params.gamma * (params.sigma ** 2) * time_to_go


def optimal_half_spread(params: ASParams, t: float) -> float:
    """Metade do spread otimo total, simetrico em torno da reservation price:

    delta_total = gamma*sigma^2*(T-t) + (2/gamma)*ln(1 + gamma/k)   (AS 2008, eq. 8-10)
    half_spread = delta_total / 2

    Quando gamma -> 0 (dealer neutro a risco), o primeiro termo desaparece e o
    spread colapsa para 1/k -- passa a ser determinado so pela intensidade de
    chegada de ordens (forma GLFT sem efeito de inventario).
    """
    time_to_go = max(params.T - t, 0.0)
    inventory_term = params.gamma * (params.sigma ** 2) * time_to_go
    liquidity_term = (2.0 / params.gamma) * math.log(1.0 + params.gamma / params.k)
    return (inventory_term + liquidity_term) / 2.0


def as_quotes(mid: float, q: float, params: ASParams, t: float) -> Tuple[float, float]:
    """(bid, ask) = (r - half_spread, r + half_spread)."""
    r = reservation_price(mid, q, params, t)
    half = optimal_half_spread(params, t)
    return (r - half, r + half)
