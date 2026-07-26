"""Simulador de mercado sintetico -- substituto do dado real de B3 para todo o projeto.

Gera um processo de preco fundamental latente F_t (a "verdade", nao observavel por
ninguem no mercado), um mid observado M_t que so se move PERMANENTEMENTE por meio de
fluxo de ordens informado (mecanismo estilo Glosten-Milgrom: o mercado atualiza sua
crenca sobre F_t ao observar o sinal de cada trade), e uma serie de trades com rotulo
de verdade (aggressor_side, trader_type, regime, fundamental_at_trade) conhecido no
momento da geracao -- nunca inferido a posteriori. Esse ground truth e o que permite,
nas fases seguintes do livro, medir a taxa de erro do Lee-Ready e validar se o lambda
de Kyle estimado tem o sinal e a ordem de grandeza certos.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

Side = str
TraderType = str
RegimeName = str

REGIME_NORMAL: RegimeName = "normal"
REGIME_TOXIC: RegimeName = "toxic"


def default_intraday_u_shape(tau: float) -> float:
    """Multiplicador U-shape: alto perto da abertura/fechamento (tau perto de 0 ou 1),
    baixo no meio do pregao (tau=0.5). Parabola simples calibrada para uma razao
    borda/meio-dia de ~1.6x, dentro da faixa tipica (~1.5-2x) observada em acoes
    liquidas -- fato estilizado real de bolsas, incluindo a B3."""
    return 1.0 + 0.6 * 4.0 * (tau - 0.5) ** 2


def _opposite(side: Side) -> Side:
    return "sell" if side == "buy" else "buy"


def _round_to_tick(price: float, tick_size: float) -> float:
    return round(price / tick_size) * tick_size


@dataclass(frozen=True)
class RegimeParams:
    name: RegimeName
    informed_arrival_rate: float   # ordens informadas / segundo (Poisson)
    noise_arrival_rate: float      # ordens de ruido / segundo (Poisson)
    signal_precision: float        # P(informado negocia na direcao certa), em (0.5, 1]
    spread_multiplier: float = 1.0  # >= 1, alarga o half-spread neste regime


@dataclass(frozen=True)
class RegimeSwitching:
    p_normal_to_toxic: float = 2e-5     # prob. de transicao por segundo (cadeia de Markov)
    p_toxic_to_normal: float = 5e-3     # >> p_normal_to_toxic -> surtos toxicos curtos
    event_day_probability: float = 1.0 / 22.0   # cadencia tipo Copom (~1x/mes)
    event_window_start_frac: float = 0.55       # fracao do dia (ex: meio da tarde)
    event_window_duration_frac: float = 0.05


@dataclass(frozen=True)
class MarketParams:
    s0: float = 30.0                # preco de abertura (nivel de blue-chip B3)
    tick_size: float = 0.01
    base_spread_bps: float = 8.0    # half-spread alvo em bps do preco, regime normal
    base_impact_currency: float = 0.02   # unidade de impacto permanente (ver _permanent_impact_unit)
    daily_vol: float = 0.02         # vol diaria alvo (retorno), ~ blue-chip liquido B3
    seconds_per_day: int = 23400    # sessao B3 (6h30)
    n_days: int = 20
    dt: float = 1.0
    jump_rate_per_day: float = 0.2  # saltos raros no fundamental (fat tails)
    jump_vol: float = 0.01
    trade_size: float = 100.0       # lote constante, por simplicidade
    intraday_vol_curve: Callable[[float], float] = default_intraday_u_shape
    regimes: Dict[RegimeName, RegimeParams] = field(default_factory=lambda: {
        REGIME_NORMAL: RegimeParams(REGIME_NORMAL, informed_arrival_rate=0.02,
                                     noise_arrival_rate=0.05, signal_precision=0.55,
                                     spread_multiplier=1.0),
        REGIME_TOXIC: RegimeParams(REGIME_TOXIC, informed_arrival_rate=0.08,
                                    noise_arrival_rate=0.05, signal_precision=0.75,
                                    spread_multiplier=1.8),
    })
    switching: RegimeSwitching = field(default_factory=RegimeSwitching)

    @property
    def reference_informed_rate(self) -> float:
        """Normaliza o impacto permanente pelo regime normal (ver _permanent_impact_unit)."""
        return self.regimes[REGIME_NORMAL].informed_arrival_rate


@dataclass(frozen=True)
class SimulatedTrade:
    timestamp: float
    day: int
    price: float
    size: float
    aggressor_side: Side          # "buy" | "sell"  -- GROUND TRUTH
    trader_type: TraderType       # "informed" | "noise"  -- GROUND TRUTH
    regime: RegimeName            # "normal" | "toxic"  -- GROUND TRUTH
    mid_before: float
    mid_after: float
    fundamental_at_trade: float   # F_t no instante do trade -- nao observavel num mercado real,
                                   # exposto aqui apenas para validar o mecanismo do simulador


@dataclass(frozen=True)
class Quote:
    timestamp: float
    day: int
    bid: float
    ask: float
    mid: float
    regime: RegimeName

    @property
    def half_spread(self) -> float:
        return (self.ask - self.bid) / 2.0


@dataclass
class SimulationResult:
    trades: List[SimulatedTrade]
    quotes: List[Quote]
    fundamental: List[Tuple[float, int, float]]   # (timestamp, day, F_t), amostragem esparsa
    params: MarketParams


def _permanent_impact_unit(params: MarketParams, regime: RegimeParams) -> float:
    """Impacto permanente por trade informado (mecanismo estilo Glosten-Milgrom).

    Nao e escolhido a dedo por regime: cresce com a informatividade do sinal
    (2*signal_precision - 1, que vai a zero quando o sinal e ruido puro) e com a
    intensidade de chegada informada relativa ao regime normal. Como o regime
    toxico tem AMBOS maiores por construcao, o lambda efetivo do regime toxico
    fica estruturalmente maior -- e exatamente o experimento natural que a Fase 3
    (Kyle's lambda por regime) precisa, e a razao esta declarada aqui, nao
    escondida como coincidencia.
    """
    informativeness = max(0.0, 2.0 * regime.signal_precision - 1.0)
    intensity_factor = regime.informed_arrival_rate / params.reference_informed_rate
    return params.base_impact_currency * informativeness * intensity_factor


def simulate_market(params: MarketParams, seed: Optional[int] = None) -> SimulationResult:
    """Loop orientado a eventos (thinning por passo dt) que gera trades e quotes
    com rotulo de verdade conhecido. Ver docstring do modulo para o mecanismo
    permanente (informado) vs. transitorio (ruido, bid-ask bounce)."""
    rng = np.random.default_rng(seed)

    trades: List[SimulatedTrade] = []
    quotes: List[Quote] = []
    fundamental: List[Tuple[float, int, float]] = []

    dt = params.dt
    heartbeat_seconds = 30.0
    steps_per_heartbeat = max(1, int(heartbeat_seconds / dt))

    day_open = params.s0

    for day in range(params.n_days):
        f_t = day_open
        m_t = day_open
        regime_state: RegimeName = REGIME_NORMAL
        is_event_day = rng.random() < params.switching.event_day_probability
        event_start = params.switching.event_window_start_frac * params.seconds_per_day
        event_end = event_start + params.switching.event_window_duration_frac * params.seconds_per_day

        n_steps = int(params.seconds_per_day / dt)
        last_regime_recorded: Optional[RegimeName] = None

        for step in range(n_steps):
            t = step * dt
            tau = t / params.seconds_per_day
            abs_ts = day * params.seconds_per_day + t

            forced_toxic = is_event_day and (event_start <= t < event_end)
            if not forced_toxic:
                if regime_state == REGIME_NORMAL:
                    if rng.random() < params.switching.p_normal_to_toxic * dt:
                        regime_state = REGIME_TOXIC
                else:
                    if rng.random() < params.switching.p_toxic_to_normal * dt:
                        regime_state = REGIME_NORMAL
            effective_regime_name = REGIME_TOXIC if forced_toxic else regime_state
            regime = params.regimes[effective_regime_name]

            u = params.intraday_vol_curve(tau)

            sigma_step = (params.daily_vol / math.sqrt(params.seconds_per_day)) * u
            z = rng.standard_normal()
            f_t *= math.exp(sigma_step * math.sqrt(dt) * z - 0.5 * (sigma_step ** 2) * dt)

            if rng.random() < params.jump_rate_per_day / params.seconds_per_day * dt:
                jump = rng.standard_normal() * params.jump_vol
                f_t *= math.exp(jump)

            def _quote_prices(mid: float) -> Tuple[float, float]:
                half_spread = (params.base_spread_bps / 10000.0) * params.s0 / 2.0 * regime.spread_multiplier
                return (_round_to_tick(mid - half_spread, params.tick_size),
                        _round_to_tick(mid + half_spread, params.tick_size))

            bid, ask = _quote_prices(m_t)

            rate_informed = regime.informed_arrival_rate * u
            rate_noise = regime.noise_arrival_rate * u

            m_changed = False

            if rng.random() < rate_informed * dt:
                true_dir: Side = "buy" if f_t >= m_t else "sell"
                side = true_dir if rng.random() < regime.signal_precision else _opposite(true_dir)
                price = ask if side == "buy" else bid
                mid_before = m_t
                impact = _permanent_impact_unit(params, regime)
                m_t = m_t + impact if side == "buy" else m_t - impact
                trades.append(SimulatedTrade(
                    timestamp=abs_ts, day=day, price=price, size=params.trade_size,
                    aggressor_side=side, trader_type="informed", regime=effective_regime_name,
                    mid_before=mid_before, mid_after=m_t, fundamental_at_trade=f_t,
                ))
                bid, ask = _quote_prices(m_t)
                m_changed = True

            if rng.random() < rate_noise * dt:
                side = "buy" if rng.random() < 0.5 else "sell"
                price = ask if side == "buy" else bid
                trades.append(SimulatedTrade(
                    timestamp=abs_ts, day=day, price=price, size=params.trade_size,
                    aggressor_side=side, trader_type="noise", regime=effective_regime_name,
                    mid_before=m_t, mid_after=m_t, fundamental_at_trade=f_t,
                ))

            if m_changed or effective_regime_name != last_regime_recorded or step % steps_per_heartbeat == 0:
                quotes.append(Quote(
                    timestamp=abs_ts, day=day, bid=bid, ask=ask, mid=m_t,
                    regime=effective_regime_name,
                ))
                last_regime_recorded = effective_regime_name

            if step % steps_per_heartbeat == 0:
                fundamental.append((abs_ts, day, f_t))

        day_open = m_t

    return SimulationResult(trades=trades, quotes=quotes, fundamental=fundamental, params=params)
