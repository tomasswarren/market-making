"""Fase 3: estima o lambda de Kyle por regime (ground truth e via Lee-Ready) --
produz as figuras/numeros de book/fase3_kyle_lambda.qmd.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _common import DATA_DIR, FIGURES_DIR, KYLE_WINDOW_SECONDS, ensure_dirs

from mm_acoes.data.persistence import load_simulation
from mm_acoes.data.trade_classification import classify_lee_ready
from mm_acoes.pricing.kyle_lambda import bucket_by_time, estimate_lambda_by_regime


def _fig_price_change_vs_flow(buckets):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"normal": "steelblue", "toxic": "crimson"}
    for regime, group in buckets.groupby("regime"):
        ax.scatter(group["signed_flow"], group["price_change"], s=10, alpha=0.5,
                   color=colors.get(regime, "gray"), label=regime)
    ax.set_xlabel("fluxo assinado na janela (acoes)")
    ax.set_ylabel("variacao do mid na janela (R$)")
    ax.set_title(f"Preco vs. fluxo assinado (janelas de {int(KYLE_WINDOW_SECONDS)}s)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fase3_dispersao_preco_fluxo.png", dpi=130)
    plt.close(fig)


def _fig_lambda_by_regime(lambdas_gt, lambdas_lr):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    regimes = sorted(set(lambdas_gt) | set(lambdas_lr))
    x = np.arange(len(regimes))
    width = 0.35
    gt_vals = [lambdas_gt[r].lambda_hat if r in lambdas_gt else 0 for r in regimes]
    lr_vals = [lambdas_lr[r].lambda_hat if r in lambdas_lr else 0 for r in regimes]
    ax.bar(x - width / 2, gt_vals, width, label="ground truth", color="black")
    ax.bar(x + width / 2, lr_vals, width, label="Lee-Ready", color="orange")
    ax.set_xticks(x); ax.set_xticklabels(regimes)
    ax.set_ylabel("lambda estimado (R$ por acao)")
    ax.set_title("Lambda de Kyle por regime: ground truth vs. Lee-Ready")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fase3_lambda_por_regime.png", dpi=130)
    plt.close(fig)


def main():
    ensure_dirs()
    simulation = load_simulation(DATA_DIR)
    trades, quotes = simulation.trades, simulation.quotes

    buckets_gt = bucket_by_time(trades, quotes, KYLE_WINDOW_SECONDS)
    lambdas_gt = estimate_lambda_by_regime(trades, quotes, KYLE_WINDOW_SECONDS)

    lee_ready_labels = classify_lee_ready(trades, quotes)
    lambdas_lr = estimate_lambda_by_regime(trades, quotes, KYLE_WINDOW_SECONDS, labels=lee_ready_labels)

    for regime, res in lambdas_gt.items():
        print(f"[ground truth] regime={regime}: lambda={res.lambda_hat:.6f} "
              f"se={res.se:.6f} t={res.t_stat:.2f} R2={res.r_squared:.3f} n={res.n_obs}")
    for regime, res in lambdas_lr.items():
        print(f"[lee-ready]    regime={regime}: lambda={res.lambda_hat:.6f} "
              f"se={res.se:.6f} t={res.t_stat:.2f} R2={res.r_squared:.3f} n={res.n_obs}")

    if "normal" in lambdas_gt and "toxic" in lambdas_gt:
        ratio = lambdas_gt["toxic"].lambda_hat / lambdas_gt["normal"].lambda_hat
        print(f"razao lambda_toxico / lambda_normal (ground truth): {ratio:.2f}x")

    _fig_price_change_vs_flow(buckets_gt)
    _fig_lambda_by_regime(lambdas_gt, lambdas_lr)
    print(f"figuras salvas em {FIGURES_DIR}")


if __name__ == "__main__":
    main()
