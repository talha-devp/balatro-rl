"""Figures for the README report: agent comparison, ablations, exploration schedule.

    uv run python scripts/plot_report.py

Every number is read from the evaluation files in results/ (200 games per agent; written by
shop_stats.py), so the figures can be regenerated after re-running any evaluation.
Writes results/figures/{comparison,ablation,exploration}.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "figures"
GREY, LIGHT, DARK, RED, GOLD = "#8a8a8a", "#7fa7cf", "#1f4f8b", "#d1495b", "#c9a03c"


def blinds(path: str) -> float:
    """Mean blinds beaten of the (single) agent stored in a shop_stats.py / eval json."""
    d = json.loads((RES / path).read_text(encoding="utf-8"))
    if "agents" in d:  # Jackdaw-style eval_results.json
        return float(d["agents"]["ppo_greedy"]["blinds_beaten"])
    if "blinds_mean" in d:  # eval_dqn.py
        return float(d["blinds_mean"])
    (v,) = [v for v in d.values() if isinstance(v, dict) and "blinds_beaten" in v]
    b = v["blinds_beaten"]
    return float(b["mean"] if isinstance(b, dict) else b)


def agent(path: str, key: str) -> float:
    return float(json.loads((RES / path).read_text(encoding="utf-8"))[key]["blinds_beaten"]["mean"])


def seeds(paths: list[str]) -> tuple[float, float]:
    x = np.array([blinds(p) for p in paths])
    return float(x.mean()), float(x.std(ddof=1))


def comparison() -> None:
    nola = ["round3/s2-full-nola.json"] + [f"round3/s2-full-nola-seed{s}.json" for s in range(1, 5)]
    la6 = ["round3/s2-full-la6.json"] + [f"round4/s2-full-la6-seed{s}.json" for s in range(1, 5)]
    nq = ["round3/nq-la6-seed0.json"] + [f"round4/nq-la6-seed{s}.json" for s in range(1, 5)]
    dqn = [agent("shop_stats_round1.json", "dqn"),
           agent("shop_stats_round2.json", "dqn_s1_best"), agent("shop_stats_round2.json", "dqn_s2_best")]
    holdout = [f"final/final-holdout-hand{s}.json" for s in range(5)]
    rows = [  # label, mean, std over training seeds (0 if one run), colour
        ("Random agent", agent("shop_stats_round1.json", "random"), 0, GREY),
        ("Index-based DQN, 5M steps (3 seeds)", float(np.mean(dqn)), float(np.std(dqn, ddof=1)), GOLD),
        ("PPO, 25M steps", blinds("round3/ppo30m.json"), 0, GOLD),
        ("Rule-based (heuristic) agent", agent("shop_stats_round1.json", "smart"), 0, GREY),
        ("Linear Q, no lookahead (5 seeds)", *seeds(nola), LIGHT),
        ("Neural Q, lookahead (5 seeds)", *seeds(nq), RED),
        ("Linear Q, lookahead (5 seeds)", *seeds(la6), DARK),
        ("Linear Q + model-based shop,\nholdout games (5 seeds)", *seeds(holdout), DARK),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    y = np.arange(len(rows))
    for k, (label, m, s, c) in enumerate(rows):
        ax.barh(k, m, color=c, height=0.62, xerr=s if s else None, capsize=3, error_kw={"lw": 1, "ecolor": "#333"})
        ax.text(m + (s or 0) + 0.15, k, f"{m:.2f}" + (f" ± {s:.2f}" if s else ""), va="center", fontsize=8.5)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8.5)
    ax.axvline(12, color="#555", ls="--", lw=1)
    ax.text(12.15, 2.5, "goal: 12 blinds (ante 5)", fontsize=8, color="#444", rotation=90, va="center")
    ax.set_xlabel("Blinds beaten per run (mean over 200 games; ± std over training seeds)")
    ax.set_xlim(0, 15)
    ax.grid(axis="x", alpha=0.25)
    ax.set_title("All agents on the same 200 games", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "comparison.png")
    plt.close(fig)


def ablation() -> None:
    rows = [  # one change at a time, training seed 0, the same 200 test games
        ("First version: estimated scores,\nshaped reward, env action table", agent("shop_stats_round2.json", "approxq_hand_best")),
        ("+ exact engine scores", blinds("round3/s1-preview-shaped.json")),
        ("+ reward = +1 per blind", blinds("round3/s1-preview-blinds.json")),
        ("+ all card selections, guided exploration", blinds("round3/s2-full-nola.json")),
        ("+ Monte Carlo discard lookahead", blinds("round3/s2-full-la6.json")),
        ("+ model-based joker buying", blinds("round4/simshop-la6-m12.json")),
        ("+ joker replacement", blinds("round4/simshop-m12-rep01.json")),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=150)
    prev = None
    for k, (label, v) in enumerate(rows):
        c = DARK if k < 5 else RED
        ax.barh(k, v, color=c, height=0.62)
        delta = "" if prev is None else f"  ({v - prev:+.2f})"
        ax.text(v + 0.15, k, f"{v:.2f}{delta}", va="center", fontsize=8.5)
        prev = v
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(agent("shop_stats_round1.json", "smart"), color="#555", ls=":", lw=1)
    ax.text(agent("shop_stats_round1.json", "smart") + 0.1, len(rows) - 0.45, "rule-based agent", fontsize=8, color="#444")
    ax.set_xlim(0, 15)
    ax.set_xlabel("Blinds beaten (200 test games, training seed 0)")
    ax.set_title("Ablation: adding one change at a time (blue: hand learner, red: shop)", fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "ablation.png")
    plt.close(fig)


def exploration() -> None:
    ep = np.arange(0, 1501)
    eps = 0.5 + np.minimum(1, ep / 750) * (0.02 - 0.5)  # linear / neural Q: 0.5 -> 0.02 over the first 50%
    fig, ax = plt.subplots(figsize=(7.5, 3.0), dpi=150)
    ax.fill_between(ep, eps, color=GOLD, alpha=0.35, lw=0, label="explore: take the rule-based agent's action")
    ax.fill_between(ep, eps, 1, color=DARK, alpha=0.18, lw=0, label="exploit: greedy action, argmax of Q")
    ax.plot(ep, eps, color=DARK, lw=2)
    ax.text(760, 0.05, "ε = 0.02 from episode 750 on", fontsize=8, color="#333")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("share of decisions")
    ax.set_xlim(0, 1500)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_title("ε-greedy exploration of the Q-learners (ε: 0.5 → 0.02, linear decay)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "exploration.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    comparison()
    ablation()
    exploration()
    print("wrote", ", ".join(str(OUT / f"{n}.png") for n in ("comparison", "ablation", "exploration")))


if __name__ == "__main__":
    main()
