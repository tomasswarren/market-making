"""Fase 1: gera o mercado sintetico canonico usado por todas as fases seguintes,
salva a rodada em data/raw/sim_default/ e produz as figuras de book/fase1_simulador.qmd.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _common import DATA_DIR, FIGURES_DIR, SIMULATION_SEED, build_market_params, ensure_dirs

from mm_acoes.data.persistence import save_simulation
from mm_acoes.data.simulator import REGIME_NORMAL, REGIME_TOXIC, simulate_market


def _fig_mid_and_tape(result, params):
    day0_quotes = [q for q in result.quotes if q.day == 0]
    day0_trades = [t for t in result.trades if t.day == 0]

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    ts_q = [q.timestamp / 60 for q in day0_quotes]
    mids = [q.mid for q in day0_quotes]
    bids = [q.bid for q in day0_quotes]
    asks = [q.ask for q in day0_quotes]
    axes[0].plot(ts_q, mids, color="black", lw=1, label="mid")
    axes[0].fill_between(ts_q, bids, asks, color="gray", alpha=0.3, label="bid-ask")
    toxic_ts = [q.timestamp / 60 for q in day0_quotes if q.regime == REGIME_TOXIC]
    for tt in toxic_ts:
        axes[0].axvspan(tt - 0.5, tt + 0.5, color="red", alpha=0.05)
    axes[0].set_ylabel("preco (R$)")
    axes[0].set_title("Dia 0 -- mid, bid-ask e regime (sombreado = toxico)")
    axes[0].legend(loc="upper right")

    informed = [t for t in day0_trades if t.trader_type == "informed"]
    noise = [t for t in day0_trades if t.trader_type == "noise"]
    axes[1].scatter([t.timestamp / 60 for t in noise], [t.price for t in noise],
                     s=6, color="steelblue", alpha=0.5, label="ruido")
    axes[1].scatter([t.timestamp / 60 for t in informed], [t.price for t in informed],
                     s=10, color="crimson", alpha=0.7, label="informado")
    axes[1].set_xlabel("minutos desde a abertura")
    axes[1].set_ylabel("preco do trade (R$)")
    axes[1].set_title("Tape de trades por tipo de trader")
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fase1_mid_e_tape.png", dpi=130)
    plt.close(fig)


def _fig_spread_histogram(result, params):
    spreads_bps = np.array([(q.ask - q.bid) / q.mid * 10000 for q in result.quotes])
    regimes = np.array([q.regime for q in result.quotes])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(spreads_bps[regimes == REGIME_NORMAL], bins=30, alpha=0.6, label="normal", color="steelblue")
    ax.hist(spreads_bps[regimes == REGIME_TOXIC], bins=30, alpha=0.6, label="toxico", color="crimson")
    ax.axvline(params.base_spread_bps * 2, color="black", ls="--", lw=1, label="spread alvo (normal)")
    ax.set_xlabel("spread (bps)")
    ax.set_ylabel("frequencia")
    ax.set_title("Distribuicao do spread cotado, por regime")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fase1_histograma_spread.png", dpi=130)
    plt.close(fig)


def _fig_regime_and_uday(result, params):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    counts = {
        REGIME_NORMAL: sum(1 for t in result.trades if t.regime == REGIME_NORMAL),
        REGIME_TOXIC: sum(1 for t in result.trades if t.regime == REGIME_TOXIC),
    }
    axes[0].bar(counts.keys(), counts.values(), color=["steelblue", "crimson"])
    axes[0].set_title("Trades por regime (toda a amostra)")
    axes[0].set_ylabel("n. de trades")

    taus = np.linspace(0, 1, 200)
    u = [params.intraday_vol_curve(tau) for tau in taus]
    axes[1].plot(taus, u, color="black")
    axes[1].set_title("Curva U-shape intradiaria (multiplicador)")
    axes[1].set_xlabel("fracao do dia")
    axes[1].set_ylabel("multiplicador")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fase1_regime_e_ushape.png", dpi=130)
    plt.close(fig)


def main():
    ensure_dirs()
    params = build_market_params()
    result = simulate_market(params, seed=SIMULATION_SEED)
    save_simulation(result, DATA_DIR)

    n_trades = len(result.trades)
    n_informed = sum(1 for t in result.trades if t.trader_type == "informed")
    n_toxic = sum(1 for t in result.trades if t.regime == REGIME_TOXIC)
    avg_spread_bps = np.mean([(q.ask - q.bid) / q.mid * 10000 for q in result.quotes])

    print(f"dias simulados: {params.n_days}")
    print(f"trades totais: {n_trades} ({n_trades / params.n_days:.0f}/dia)")
    print(f"fracao informada: {n_informed / n_trades:.1%}")
    print(f"fracao em regime toxico: {n_toxic / n_trades:.1%}")
    print(f"spread medio cotado: {avg_spread_bps:.2f} bps (alvo normal: {params.base_spread_bps:.1f} bps)")

    _fig_mid_and_tape(result, params)
    _fig_spread_histogram(result, params)
    _fig_regime_and_uday(result, params)
    print(f"figuras salvas em {FIGURES_DIR}")
    print(f"simulacao salva em {DATA_DIR}")


if __name__ == "__main__":
    main()
