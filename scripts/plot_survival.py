"""Survival curves for the report: share of runs that beat at least b blinds, for several agents.

    uv run python scripts/plot_survival.py --out results/figures/survival

Reads per-game results (death_analysis.py --out files in results/per_seed/, or shop_stats.py outputs with
"per_seed_blinds") for the same 200 test games.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
AGENTS = [  # (label, file, color)
    ("Rule-based agent", "results/per_seed/smart.json", "#888888"),
    ("PPO (5M steps)", "results/per_seed/ppo.json", "#c49a3a"),
    ("Linear Q, rule-based shop", "results/per_seed/approxq_nola.json", "#7fa7cf"),
    ("Linear Q + lookahead, model-based shop", "results/round4/simshop-m12-rep01.json", "#1f4f8b"),
]


def blinds(path: Path) -> np.ndarray:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return np.array([r["blinds_beaten"] for r in data], float)
    return np.array(next(iter(data.values()))["per_seed_blinds"], float)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/figures/survival")
    a = p.parse_args()
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    b = np.arange(0, 25)
    for label, f, color in AGENTS:
        path = ROOT / f
        if not path.exists():
            continue
        x = blinds(path)
        ax.step(b, [(x >= k).mean() * 100 for k in b], where="post", color=color, lw=2,
                label=f"{label} (mean {x.mean():.2f})")
    for ante in range(1, 8):
        ax.axvline(3 * ante, color="#ddd", lw=0.8, zorder=0)
        ax.text(3 * ante - 1.5, 101, f"ante {ante}", ha="center", va="bottom", fontsize=7, color="#777")
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Blinds beaten b")
    ax.set_ylabel("Runs beating at least b blinds (%)")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.93))
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"))
    fig.savefig(out.with_suffix(".pdf"))
    print("wrote", out.with_suffix(".png"))


if __name__ == "__main__":
    main()
