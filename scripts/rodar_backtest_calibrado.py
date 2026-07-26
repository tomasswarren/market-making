"""Fase 5: calibra sigma/A/k a partir dos dados simulados e compara o P&L do
motor AS/GLFT naive vs. calibrado via Monte Carlo walk-forward -- produz as
figuras/numeros de book/fase5_backtest_calibrado.qmd.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _common import (
    CALIBRATION_MIN_DAYS,
    DATA_DIR,
    FIGURES_DIR,
    KYLE_WINDOW_SECONDS,
    QUOTE_SIZE,
    build_naive_as_params,
    ensure_dirs,
)

from mm_acoes.backtest.calibration_comparison import compare_naive_vs_calibrated
from mm_acoes.backtest.statistics import summarize
from mm_acoes.data.persistence import load_simulation
from mm_acoes.strategy.calibration import calibrate_as_params

ANNUALIZATION_FACTOR = 252.0


def _fig_pnl_comparison(comparison):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(comparison.days_tested, np.cumsum(comparison.naive_pnls), label="naive", color="steelblue")
    axes[0].plot(comparison.days_tested, np.cumsum(comparison.calibrated_pnls), label="calibrado", color="crimson")
    axes[0].set_xlabel("dia")
    axes[0].set_ylabel("P&L acumulado (R$)")
    axes[0].set_title("P&L acumulado: naive vs. calibrado (walk-forward)")
    axes[0].legend()
    axes[0].axhline(0, color="black", lw=0.6)

    axes[1].hist(comparison.naive_pnls, bins=20, alpha=0.6, label="naive", color="steelblue")
    axes[1].hist(comparison.calibrated_pnls, bins=20, alpha=0.6, label="calibrado", color="crimson")
    axes[1].set_xlabel("P&L diario (R$)")
    axes[1].set_title("Distribuicao do P&L diario")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fase5_pnl_naive_vs_calibrado.png", dpi=130)
    plt.close(fig)


def _fig_drawdown(comparison):
    def drawdown_curve(pnl):
        cumulative = np.cumsum(pnl)
        running_max = np.maximum.accumulate(cumulative)
        return running_max - cumulative

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(comparison.days_tested, drawdown_curve(comparison.naive_pnls),
                     color="steelblue", alpha=0.4, label="naive")
    ax.fill_between(comparison.days_tested, drawdown_curve(comparison.calibrated_pnls),
                     color="crimson", alpha=0.4, label="calibrado")
    ax.set_xlabel("dia")
    ax.set_ylabel("drawdown (R$, distancia do pico anterior)")
    ax.set_title("Drawdown acumulado: naive vs. calibrado")
    ax.invert_yaxis()
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fase5_drawdown.png", dpi=130)
    plt.close(fig)


def main():
    ensure_dirs()
    simulation = load_simulation(DATA_DIR)
    naive = build_naive_as_params()

    full_calibration = calibrate_as_params(simulation, naive, gamma=naive.gamma, window_seconds=KYLE_WINDOW_SECONDS)
    print("parametros naive:     ", naive)
    print("parametros calibrados:", full_calibration.calibrated)
    print("fallback de k usado?  ", full_calibration.k_fallback_used)

    comparison = compare_naive_vs_calibrated(
        simulation, naive, gamma=naive.gamma,
        min_calibration_days=CALIBRATION_MIN_DAYS, quote_size=QUOTE_SIZE,
        window_seconds=KYLE_WINDOW_SECONDS,
    )

    print(f"dias testados: {len(comparison.days_tested)}")
    print(f"P&L total naive:     {comparison.naive_pnls.sum():.2f}")
    print(f"P&L total calibrado: {comparison.calibrated_pnls.sum():.2f}")
    print(f"P&L medio/dia naive:     {comparison.naive_pnls.mean():.2f} "
          f"(desvio {comparison.naive_pnls.std():.2f})")
    print(f"P&L medio/dia calibrado: {comparison.calibrated_pnls.mean():.2f} "
          f"(desvio {comparison.calibrated_pnls.std():.2f})")

    n_calibrated_wins = int(np.sum(comparison.calibrated_pnls > comparison.naive_pnls))
    print(f"dias em que o calibrado supera o naive: {n_calibrated_wins}/{len(comparison.days_tested)}")

    naive_summary = summarize(comparison.naive_pnls, annualization_factor=ANNUALIZATION_FACTOR)
    calibrated_summary = summarize(comparison.calibrated_pnls, annualization_factor=ANNUALIZATION_FACTOR)
    print(f"naive:     sharpe={naive_summary.sharpe:.2f}  sortino={naive_summary.sortino:.2f}  "
          f"max_drawdown={naive_summary.max_drawdown:.2f}  calmar={naive_summary.calmar:.2f}")
    print(f"calibrado: sharpe={calibrated_summary.sharpe:.2f}  sortino={calibrated_summary.sortino:.2f}  "
          f"max_drawdown={calibrated_summary.max_drawdown:.2f}  calmar={calibrated_summary.calmar:.2f}")

    _fig_pnl_comparison(comparison)
    _fig_drawdown(comparison)
    print(f"figuras salvas em {FIGURES_DIR}")


if __name__ == "__main__":
    main()
