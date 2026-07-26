"""Fase 4: decompoe o spread efetivo em realized spread e price impact, por
regime e por tipo de trader -- produz as figuras/numeros de
book/fase4_decomposicao_spread.qmd.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _common import DATA_DIR, FIGURES_DIR, IMPACT_HORIZON_SECONDS, ensure_dirs

from mm_acoes.data.persistence import load_simulation
from mm_acoes.pricing.spread_decomposition import decompose_by_group, decompose_spread


def _fig_decomposition_bars(decomposed, title, filename):
    groups = list(decomposed.keys())
    realized = [decomposed[g].mean_realized_spread for g in groups]
    impact = [decomposed[g].mean_price_impact for g in groups]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = range(len(groups))
    ax.bar(x, realized, label="realized spread (o dealer guarda)", color="seagreen")
    ax.bar(x, impact, bottom=realized, label="price impact (selecao adversa)", color="crimson")
    ax.set_xticks(list(x)); ax.set_xticklabels(groups)
    ax.set_ylabel("R$ por trade (convencao 2*D*...)")
    ax.set_title(title)
    ax.legend()
    ax.axhline(0, color="black", lw=0.8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=130)
    plt.close(fig)


def main():
    ensure_dirs()
    simulation = load_simulation(DATA_DIR)
    trades, quotes = simulation.trades, simulation.quotes

    overall = decompose_spread(trades, quotes, IMPACT_HORIZON_SECONDS)
    print(f"geral: effective={overall.mean_effective_spread:.5f} "
          f"realized={overall.mean_realized_spread:.5f} impact={overall.mean_price_impact:.5f} "
          f"n={overall.n_trades}")

    by_regime = decompose_by_group(trades, quotes, IMPACT_HORIZON_SECONDS, [t.regime for t in trades])
    for regime, dec in by_regime.items():
        print(f"regime={regime}: effective={dec.mean_effective_spread:.5f} "
              f"realized={dec.mean_realized_spread:.5f} impact={dec.mean_price_impact:.5f} n={dec.n_trades}")

    by_trader_type = decompose_by_group(trades, quotes, IMPACT_HORIZON_SECONDS, [t.trader_type for t in trades])
    for tt, dec in by_trader_type.items():
        print(f"trader_type={tt}: effective={dec.mean_effective_spread:.5f} "
              f"realized={dec.mean_realized_spread:.5f} impact={dec.mean_price_impact:.5f} n={dec.n_trades}")

    _fig_decomposition_bars(by_regime, "Decomposicao do spread por regime", "fase4_decomposicao_regime.png")
    _fig_decomposition_bars(by_trader_type, "Decomposicao do spread por tipo de trader",
                             "fase4_decomposicao_trader_type.png")
    print(f"figuras salvas em {FIGURES_DIR}")


if __name__ == "__main__":
    main()
