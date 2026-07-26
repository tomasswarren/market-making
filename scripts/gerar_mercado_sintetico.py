"""Fase 1: gera o mercado sintetico canonico (motor LOB+Hawkes) usado por
todas as fases seguintes, salva a rodada em data/raw/sim_default/ e produz
as figuras de book/fase1_simulador.qmd -- incluindo o painel de validacao
contra fatos estilizados reais (nao contra as formulas do proprio gerador).
"""
from __future__ import annotations

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _common import DATA_DIR, FIGURES_DIR, SIMULATION_SEED, build_market_params, ensure_dirs

from mm_acoes.data.persistence import save_simulation
from mm_acoes.data.regimes import REGIME_NORMAL, REGIME_TOXIC
from mm_acoes.data.simulator import simulate_market
from mm_acoes.diagnostics.stylized_facts import (
    excess_kurtosis,
    impact_concavity_slope,
    impact_vs_size,
    order_flow_sign_acf,
    volatility_clustering_acf,
)
from mm_acoes.pricing.spread_decomposition import mid_array_at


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
                     s=6, color="steelblue", alpha=0.5, label="ruido (bucket)")
    axes[1].scatter([t.timestamp / 60 for t in informed], [t.price for t in informed],
                     s=10, color="crimson", alpha=0.7, label="informado (top-quartil)")
    axes[1].set_xlabel("minutos desde a abertura")
    axes[1].set_ylabel("preco do trade (R$)")
    axes[1].set_title("Tape de trades (cor = bucket derivado de signal_precision)")
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fase1_mid_e_tape.png", dpi=130)
    plt.close(fig)


def _fig_depth_heatmap(result, params):
    snaps = [s for s in result.depth_snapshots if s.day == 0]
    if not snaps:
        return
    bid_matrix = np.array([s.bid_volumes for s in snaps]).T
    ask_matrix = np.array([s.ask_volumes for s in snaps]).T
    ts = [s.timestamp / 60 for s in snaps]

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    im0 = axes[0].imshow(ask_matrix, aspect="auto", origin="lower", cmap="Reds",
                          extent=[ts[0], ts[-1], 0, ask_matrix.shape[0]])
    axes[0].set_title("Profundidade do lado ASK por nivel (dia 0)")
    axes[0].set_ylabel("nivel (0 = touch)")
    fig.colorbar(im0, ax=axes[0], label="volume")

    im1 = axes[1].imshow(bid_matrix, aspect="auto", origin="lower", cmap="Blues",
                          extent=[ts[0], ts[-1], 0, bid_matrix.shape[0]])
    axes[1].set_title("Profundidade do lado BID por nivel (dia 0)")
    axes[1].set_ylabel("nivel (0 = touch)")
    axes[1].set_xlabel("minutos desde a abertura")
    fig.colorbar(im1, ax=axes[1], label="volume")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fase1_heatmap_profundidade.png", dpi=130)
    plt.close(fig)


def _fig_precision_histogram(result):
    precisions_normal = [t.signal_precision for t in result.trades if t.regime == REGIME_NORMAL]
    precisions_toxic = [t.signal_precision for t in result.trades if t.regime == REGIME_TOXIC]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(precisions_normal, bins=40, alpha=0.6, label="normal", color="steelblue", density=True)
    if precisions_toxic:
        ax.hist(precisions_toxic, bins=40, alpha=0.6, label="toxico", color="crimson", density=True)
    ax.set_xlabel("signal_precision (continuo, por ordem)")
    ax.set_ylabel("densidade")
    ax.set_title("Distribuicao de precisao de sinal por regime (nao mais um flag binario)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fase1_histograma_precisao.png", dpi=130)
    plt.close(fig)


def _fig_regime_and_ushape(result, params):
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


def _fig_stylized_facts_panel(result):
    quotes = result.quotes
    t_start, t_end = quotes[0].timestamp, quotes[-1].timestamp
    sample_ts = np.arange(t_start, t_end, 10.0)
    mids = mid_array_at(quotes, sample_ts)
    returns = np.diff(np.log(mids))

    signs = [1 if t.aggressor_side == "buy" else -1 for t in result.trades]
    sizes, impacts = impact_vs_size(result.trades)
    slope, r2 = impact_concavity_slope(sizes, impacts)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    axes[0, 0].hist(returns, bins=100, density=True, alpha=0.7, color="steelblue", label="simulado")
    xs = np.linspace(returns.min(), returns.max(), 200)
    gauss = (1 / (np.std(returns) * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xs - np.mean(returns)) / np.std(returns)) ** 2)
    axes[0, 0].plot(xs, gauss, color="black", ls="--", label="normal (mesma media/var)")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title(f"Retornos (kurtose excedente={excess_kurtosis(returns):.2f})")
    axes[0, 0].legend()

    acf_vol = volatility_clustering_acf(np.abs(returns), max_lag=20)
    axes[0, 1].bar(range(1, 21), acf_vol, color="darkorange")
    axes[0, 1].set_title("ACF de |retorno| (clustering de volatilidade)")
    axes[0, 1].set_xlabel("lag (janelas de 10s)")
    axes[0, 1].axhline(0, color="black", lw=0.6)

    acf_flow = order_flow_sign_acf(signs, max_lag=20)
    axes[1, 0].bar(range(1, 21), acf_flow, color="seagreen")
    axes[1, 0].set_title("ACF do sinal de fluxo de ordens")
    axes[1, 0].set_xlabel("lag (trades)")
    axes[1, 0].axhline(0, color="black", lw=0.6)

    axes[1, 1].scatter(sizes, impacts, s=4, alpha=0.3, color="purple")
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_xlabel("tamanho total da ordem")
    axes[1, 1].set_ylabel("|impacto| (R$)")
    axes[1, 1].set_title(f"Impacto vs. tamanho (inclinacao log-log={slope:.2f}, R2={r2:.2f})")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fase1_fatos_estilizados.png", dpi=130)
    plt.close(fig)

    return {"excess_kurtosis": excess_kurtosis(returns), "impact_slope": slope, "impact_r2": r2}


def main():
    ensure_dirs()
    params = build_market_params()

    t0 = time.time()
    result = simulate_market(params, seed=SIMULATION_SEED)
    elapsed = time.time() - t0
    save_simulation(result, DATA_DIR)

    n_trades = len(result.trades)
    n_informed = sum(1 for t in result.trades if t.trader_type == "informed")
    n_toxic = sum(1 for t in result.trades if t.regime == REGIME_TOXIC)
    avg_spread_bps = np.mean([(q.ask - q.bid) / q.mid * 10000 for q in result.quotes])
    mean_precision = np.mean([t.signal_precision for t in result.trades])
    mean_aligned = np.mean([t.mispricing_aligned for t in result.trades])

    print(f"tempo de simulacao: {elapsed:.1f}s ({params.n_days} dias, {params.seconds_per_day}s/dia)")
    print(f"trades totais: {n_trades} ({n_trades / params.n_days:.0f}/dia)")
    print(f"fracao bucket 'informado' (top-quartil): {n_informed / n_trades:.1%}")
    print(f"fracao em regime toxico: {n_toxic / n_trades:.1%}")
    print(f"spread medio cotado: {avg_spread_bps:.2f} bps")
    print(f"precisao media de sinal: {mean_precision:.3f}")
    print(f"taxa de alinhamento com mispricing (mispricing_aligned): {mean_aligned:.1%}")

    _fig_mid_and_tape(result, params)
    _fig_depth_heatmap(result, params)
    _fig_precision_histogram(result)
    _fig_regime_and_ushape(result, params)
    stylized = _fig_stylized_facts_panel(result)
    print(f"fatos estilizados: kurtose_excedente={stylized['excess_kurtosis']:.2f}  "
          f"inclinacao_impacto={stylized['impact_slope']:.2f}  R2={stylized['impact_r2']:.2f}")

    print(f"figuras salvas em {FIGURES_DIR}")
    print(f"simulacao salva em {DATA_DIR}")


if __name__ == "__main__":
    main()
