"""Orquestrador do mercado sintetico: liga o livro de ofertas (`lob.py`), o
motor de Hawkes (`hawkes.py`), o fundamental/sinais (`signals.py`) e os
choques de regime (`regimes.py`) em `simulate_market(params, seed)`.

Este e o design que substitui o simulador Poisson/informado-ruido antigo,
onde `signal_precision` era um flag global que tambem determinava o impacto
de preco por formula -- circular com os proprios estimadores que o livro
testa (ver `book/index.qmd`). A correcao decompoe isso em tres canais
independentes:

1. TIMING/CLUSTERING -- so o processo de Hawkes (auto/cross-excitacao entre
   MB/MS/LB/LS/CB/CS). Nunca condicionado a informacao -- rajadas de
   toxicidade emergem da propria dinamica do processo pontual.
2. VIES AGREGADO DE INFORMACAO -- `signals.aggregate_info_tilt` inclina a
   intensidade BASE de MB vs. MS na direcao de sign(F_t - M_t), com forca
   proporcional a `precision_mean` do regime. Unico ponto em que F_t/M_t
   toca o motor de Hawkes -- nunca move preco diretamente.
3. IMPACTO DE PRECO -- 100% emergente: uma ordem agressiva anda niveis reais
   do `LimitOrderBook`, consumindo volume de fila de verdade.

`aggressor_side`, `regime` seguem sendo ground truth (nunca inferidos).
`signal_precision` (continuo, por ordem) e `mispricing_aligned` (observado
POS-HOC, nao sorteado) substituem o antigo par
"trader_type binario + signal_precision por regime" como ground truth de
informatividade. `trader_type` e mantido como bucket DERIVADO (top-quartil
de `signal_precision` sorteado) so por compatibilidade com a narrativa da
Fase 4 -- documentado como descritivo, nao causal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from mm_acoes.data.hawkes import (
    HawkesParams,
    HawkesState,
    default_hawkes_params,
    next_event,
    scale_self_excitation,
)
from mm_acoes.data.lob import LOBConfig, LimitOrderBook
from mm_acoes.data.regimes import (
    REGIME_NORMAL,
    REGIME_TOXIC,
    RegimeName,
    RegimeShockParams,
    RegimeSwitching,
    default_regimes,
)
from mm_acoes.data.signals import aggregate_info_tilt, draw_order_size, fundamental_step

Side = str  # "buy" | "sell" -- lado do agressor (ground truth)

# Constantes estruturais do mecanismo de posicionamento de ordens a limite e
# cancelamento -- escolhas de MICROESTRUTURA do LOB, nao "calibracao de
# mercado" (por isso vivem aqui, nao em MarketParams): a distribuicao de
# profundidade de posicionamento de limitantes e a probabilidade de uma
# ordem a limite ser agressiva o bastante para apertar o spread.
LIMIT_PLACEMENT_DECAY = 0.7   # decaimento geometrico da prob. de posicionar no nivel i
CANCEL_FRACTION_RANGE: Tuple[float, float] = (0.10, 0.60)
INFORMED_BUCKET_QUANTILE = 0.75
HEARTBEAT_SECONDS = 30.0
IMPROVE_PROBABILITY_BASE = 0.25
IMPROVE_PROBABILITY_TARGET_TICKS = 1.0


def _improve_probability(spread: float, tick_size: float) -> float:
    """Probabilidade de uma ordem a limite ser agressiva o bastante para
    apertar o spread (em vez de so se juntar a um nivel existente) --
    CRESCE com o spread atual (em unidades de tick). Sem isso, o book deriva
    para spreads ilimitadamente largos: cada esgotamento de nivel (market
    order ou cancelamento total) so afasta o touch, e nada trazia o touch de
    volta com forca suficiente. Um spread anormalmente largo atrai mais
    liquidez agressiva -- mecanismo realista (dealers/HFTs capturam o edge
    de um spread largo) que tambem funciona como forca de reversao,
    mantendo o spread num equilibrio dinamico em vez de um passeio
    aleatorio sem limite."""
    ratio = (spread / tick_size) / IMPROVE_PROBABILITY_TARGET_TICKS
    return float(min(max(IMPROVE_PROBABILITY_BASE * ratio, 0.03), 0.9))


def default_intraday_u_shape(tau: float) -> float:
    """Multiplicador U-shape: alto perto da abertura/fechamento, baixo no
    meio do pregao -- mesma forma/calibracao do design anterior (fato
    estilizado real, nao afetado pela reconstrucao do simulador)."""
    return 1.0 + 0.6 * 4.0 * (tau - 0.5) ** 2


@dataclass(frozen=True)
class BaselineRates:
    """Intensidades base (por segundo, antes de U-shape/excitacao/tilt) para
    cada um dos 6 tipos de evento -- ver `hawkes.EVENT_TYPES`."""
    mb: float = 0.04
    ms: float = 0.04
    lb: float = 0.08
    ls: float = 0.08
    cb: float = 0.06
    cs: float = 0.06

    def as_array(self) -> np.ndarray:
        return np.array([self.mb, self.ms, self.lb, self.ls, self.cb, self.cs])


@dataclass(frozen=True)
class MarketParams:
    s0: float = 30.0
    tick_size: float = 0.01
    daily_vol: float = 0.02          # vol diaria alvo (retorno) do FUNDAMENTAL, nao do mid observado
    seconds_per_day: int = 23400
    n_days: int = 40
    jump_rate_per_day: float = 0.2
    jump_vol: float = 0.01
    base_order_size: float = 100.0
    size_precision_kappa: float = 0.6
    quote_dissemination_lag_mean: float = 0.5   # latencia media (s) ate uma quote ficar publicamente visivel
    intraday_vol_curve: Callable[[float], float] = default_intraday_u_shape
    lob: LOBConfig = field(default_factory=LOBConfig)
    hawkes: HawkesParams = field(default_factory=default_hawkes_params)
    base_rates: BaselineRates = field(default_factory=BaselineRates)
    regimes: Dict[RegimeName, RegimeShockParams] = field(default_factory=default_regimes)
    switching: RegimeSwitching = field(default_factory=RegimeSwitching)


@dataclass(frozen=True)
class SimulatedTrade:
    timestamp: float
    day: int
    price: float
    size: float
    aggressor_side: Side          # "buy" | "sell"  -- GROUND TRUTH
    regime: RegimeName            # "normal" | "toxic"  -- GROUND TRUTH (agendamento, nao mais causal do impacto)
    mid_before: float
    mid_after: float
    fundamental_at_trade: float
    trader_type: str              # "informed" | "noise" -- bucket DERIVADO (top-quartil), descritivo
    signal_precision: float       # GROUND TRUTH continuo (substitui o antigo flag binario)
    mispricing_aligned: bool      # OBSERVADO pos-hoc: (compra) == (F_t >= mid_before), nao sorteado
    order_id: int                 # agrupa fills do mesmo evento MB/MS que andou varios niveis
    level_reached: int            # niveis andados a partir do touch (0 = so tocou o topo)


@dataclass(frozen=True)
class Quote:
    timestamp: float           # instante em que o book realmente mudou (verdade)
    publish_timestamp: float   # instante em que a quote fica PUBLICAMENTE visivel (timestamp + latencia)
    day: int
    bid: float
    ask: float
    mid: float
    regime: RegimeName

    @property
    def half_spread(self) -> float:
        return (self.ask - self.bid) / 2.0


@dataclass(frozen=True)
class DepthSnapshot:
    timestamp: float
    day: int
    bid_volumes: np.ndarray
    ask_volumes: np.ndarray


@dataclass
class SimulationResult:
    trades: List[SimulatedTrade]
    quotes: List[Quote]
    fundamental: List[Tuple[float, int, float]]
    params: MarketParams
    depth_snapshots: List[DepthSnapshot] = field(default_factory=list)


def _placement_probs(n_levels: int, decay: float = LIMIT_PLACEMENT_DECAY) -> np.ndarray:
    probs = decay ** np.arange(n_levels)
    return probs / probs.sum()


def simulate_market(params: MarketParams, seed: Optional[int] = None) -> SimulationResult:
    """Loop orientado a eventos (thinning de Hawkes, ver `hawkes.next_event`)
    que gera trades e quotes com rotulo de verdade conhecido. Ver docstring
    do modulo para o mecanismo de 3 canais que substitui o design antigo."""
    rng = np.random.default_rng(seed)

    trades: List[SimulatedTrade] = []
    quotes: List[Quote] = []
    fundamental: List[Tuple[float, int, float]] = []
    depth_snapshots: List[DepthSnapshot] = []

    placement_probs = _placement_probs(params.lob.n_levels)
    informed_threshold = {
        name: shock.precision_distribution.quantile(INFORMED_BUCKET_QUANTILE)
        for name, shock in params.regimes.items()
    }
    hawkes_params_by_regime: Dict[RegimeName, HawkesParams] = {
        name: scale_self_excitation(params.hawkes, shock.excitation_multiplier)
        for name, shock in params.regimes.items()
    }

    order_id_counter = 0
    day_open = params.s0

    for day in range(params.n_days):
        f_t = day_open
        lob = LimitOrderBook(params.lob, mid0=day_open, rng=rng)
        hawkes_state = HawkesState(hawkes_params_by_regime[REGIME_NORMAL])

        regime_state: RegimeName = REGIME_NORMAL
        is_event_day = rng.random() < params.switching.event_day_probability
        event_start = params.switching.event_window_start_frac * params.seconds_per_day
        event_end = event_start + params.switching.event_window_duration_frac * params.seconds_per_day

        def effective_regime_at(t: float) -> RegimeName:
            if is_event_day and event_start <= t < event_end:
                return REGIME_TOXIC
            return regime_state

        t_prev = 0.0
        last_bid, last_ask = lob.best_bid(), lob.best_ask()
        last_regime_recorded: Optional[RegimeName] = None
        next_heartbeat = 0.0

        def record_quote_if_needed(t: float, regime_now: RegimeName, force: bool = False) -> None:
            nonlocal last_bid, last_ask, last_regime_recorded, next_heartbeat
            bid, ask = lob.best_bid(), lob.best_ask()
            is_heartbeat = t >= next_heartbeat
            if force or bid != last_bid or ask != last_ask or regime_now != last_regime_recorded or is_heartbeat:
                abs_ts = day * params.seconds_per_day + t
                lag = rng.exponential(params.quote_dissemination_lag_mean)
                quotes.append(Quote(timestamp=abs_ts, publish_timestamp=abs_ts + lag, day=day,
                                     bid=bid, ask=ask, mid=lob.mid(), regime=regime_now))
                last_bid, last_ask, last_regime_recorded = bid, ask, regime_now
            if is_heartbeat:
                fundamental.append((day * params.seconds_per_day + t, day, f_t))
                bid_vols, ask_vols = lob.snapshot()
                depth_snapshots.append(DepthSnapshot(
                    timestamp=day * params.seconds_per_day + t, day=day,
                    bid_volumes=bid_vols, ask_volumes=ask_vols,
                ))
                next_heartbeat = t + HEARTBEAT_SECONDS

        record_quote_if_needed(0.0, effective_regime_at(0.0), force=True)
        fundamental.append((day * params.seconds_per_day, day, f_t))

        while True:
            tau = t_prev / params.seconds_per_day
            u = params.intraday_vol_curve(tau)
            regime_now = effective_regime_at(t_prev)
            shock = params.regimes[regime_now]

            if hawkes_state.params is not hawkes_params_by_regime[regime_now]:
                hawkes_state.params = hawkes_params_by_regime[regime_now]

            tilt = aggregate_info_tilt(f_t, lob.mid(), shock.precision_distribution.mean(), shock.tilt_scale)
            br = params.base_rates
            base = [br.mb * u * tilt, br.ms * u / tilt, br.lb * u, br.ls * u, br.cb * u, br.cs * u]

            result = next_event(hawkes_state, base, t_prev, params.seconds_per_day, rng)
            if result is None:
                break
            t_event, event_type_idx = result
            dt = t_event - t_prev

            sigma_step = (params.daily_vol / math.sqrt(params.seconds_per_day)) * u
            jump_rate_step = (params.jump_rate_per_day * shock.jump_rate_multiplier) / params.seconds_per_day
            jump_vol_step = params.jump_vol * shock.jump_vol_multiplier
            f_t = fundamental_step(f_t, sigma_step, jump_rate_step, jump_vol_step, dt, rng)

            if not (is_event_day and event_start <= t_event < event_end):
                if regime_state == REGIME_NORMAL:
                    if rng.random() < 1.0 - math.exp(-params.switching.p_normal_to_toxic * dt):
                        regime_state = REGIME_TOXIC
                else:
                    if rng.random() < 1.0 - math.exp(-params.switching.p_toxic_to_normal * dt):
                        regime_state = REGIME_NORMAL
            regime_at_event = effective_regime_at(t_event)
            shock_at_event = params.regimes[regime_at_event]
            abs_ts = day * params.seconds_per_day + t_event

            event_name = ("MB", "MS", "LB", "LS", "CB", "CS")[event_type_idx]

            if event_name in ("MB", "MS"):
                aggressor: Side = "buy" if event_name == "MB" else "sell"
                precision = float(shock_at_event.precision_distribution.sample(rng, 1)[0])
                size = draw_order_size(params.base_order_size, precision, params.size_precision_kappa, rng)

                fixed_bid, fixed_ask = lob.best_bid(), lob.best_ask()
                mid_before_order = lob.mid()
                fills = lob.market_order(aggressor, size)
                mid_after_order = lob.mid()

                order_id_counter += 1
                mispricing_aligned = (aggressor == "buy") == (f_t >= mid_before_order)
                trader_type = "informed" if precision >= informed_threshold[regime_at_event] else "noise"

                for fill in fills:
                    mid_before_fill = (fixed_bid + fill.price) / 2.0 if aggressor == "buy" else (fill.price + fixed_ask) / 2.0
                    trades.append(SimulatedTrade(
                        timestamp=abs_ts, day=day, price=fill.price, size=fill.volume,
                        aggressor_side=aggressor, regime=regime_at_event,
                        mid_before=mid_before_fill, mid_after=mid_after_order,
                        fundamental_at_trade=f_t, trader_type=trader_type,
                        signal_precision=precision, mispricing_aligned=mispricing_aligned,
                        order_id=order_id_counter, level_reached=fill.level_idx,
                    ))

            elif event_name in ("LB", "LS"):
                book_side = "bid" if event_name == "LB" else "ask"
                volume = params.base_order_size * rng.lognormal(0.0, 0.3)
                if rng.random() < _improve_probability(lob.spread(), params.tick_size):
                    lob.improve(book_side, volume)
                else:
                    level_idx = int(rng.choice(params.lob.n_levels, p=placement_probs))
                    lob.add_limit_order(book_side, level_idx, volume)

            else:  # CB, CS
                book_side = "bid" if event_name == "CB" else "ask"
                bid_vols, ask_vols = lob.snapshot()
                vols = bid_vols if book_side == "bid" else ask_vols
                total = vols.sum()
                if total > 1e-9:
                    level_idx = int(rng.choice(params.lob.n_levels, p=vols / total))
                    frac = rng.uniform(*CANCEL_FRACTION_RANGE)
                    lob.cancel(book_side, level_idx, vols[level_idx] * frac)

            record_quote_if_needed(t_event, regime_at_event)
            t_prev = t_event

        day_open = lob.mid()

    return SimulationResult(trades=trades, quotes=quotes, fundamental=fundamental,
                             params=params, depth_snapshots=depth_snapshots)
