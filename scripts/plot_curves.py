"""Learning curves for the report: validation blinds beaten vs training episodes, mean +- std over seeds.

    uv run python scripts/plot_curves.py --out results/figures/learning_curves

Groups of runs (one per method) are read from runs/<algo>/<run>/eval.csv; every eval row is the
greedy policy on the 64 validation seeds. Baselines are drawn as horizontal lines.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "Linear Q (Method A), no lookahead, 5 seeds": [f"approxq/s2-full-nola{s}" for s in ("", "-seed1", "-seed2", "-seed3", "-seed4")],
    "Linear Q (Method A), lookahead, 5 seeds": [f"approxq/s2-full-la6{s}" for s in ("", "-seed1", "-seed2", "-seed3", "-seed4")],
    "Neural Q (Method B), lookahead, 5 seeds": [f"neuralq/nq-la6-seed{s}" for s in (0, 1, 2, 3, 4)],
}
BASELINES = {"Heuristic agent": 5.04, "Random agent": 0.0}
COLORS = ["#7fa7cf", "#1f4f8b", "#d1495b"]


def read(run: str):
    rows = list(csv.DictReader((ROOT / "runs" / run / "eval.csv").open(encoding="utf-8")))
    return np.array([float(r["episodes"]) for r in rows]), np.array([float(r["blinds_beaten"]) for r in rows])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/figures/learning_curves")
    a = p.parse_args()
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    for (label, runs), color in zip(GROUPS.items(), COLORS):
        curves = [read(r) for r in runs if (ROOT / "runs" / r / "eval.csv").exists()]
        n = min(len(y) for _, y in curves)
        x = curves[0][0][:n]
        ys = np.stack([y[:n] for _, y in curves])
        m, s = ys.mean(0), ys.std(0, ddof=1) if len(ys) > 1 else np.zeros(n)
        ax.plot(x, m, color=color, lw=2, label=f"{label}")
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.18, lw=0)
    for (label, v), ls in zip(BASELINES.items(), ("--", ":")):
        ax.axhline(v, color="#555", ls=ls, lw=1.2)
        ax.text(ax.get_xlim()[1] if False else 1510, v + 0.12, label, ha="right", va="bottom", fontsize=8, color="#444")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Blinds beaten (validation, 64 games)")
    ax.set_xlim(0, 1510)
    ax.set_ylim(-0.3, 10)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.5, frameon=False)
    ax.set_title("Learning curves (greedy policy; mean ± 1 std over seeds)", fontsize=10)
    fig.tight_layout()
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"))
    fig.savefig(out.with_suffix(".pdf"))
    print("wrote", out.with_suffix(".png"), out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
