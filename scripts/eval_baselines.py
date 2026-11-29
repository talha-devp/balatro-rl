"""Evaluate the baseline agents (random legal action, Jackdaw's hand-written smart agent).

    uv run python scripts/eval_baselines.py --episodes 200 --out results/baselines.json

Reports mean ± std over the evaluation seeds (EVAL_SEED_BASE + k), the same seeds the
trained agents are evaluated on.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "jackdaw_examples"))
import balatro_sb3 as demo  # noqa: E402
from evaluate_agents import smart_chooser  # noqa: E402

REWARD = "shaped:loss=0,score_progress=0.1,blind_beaten=0.5,boss_beaten=0.3"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--agents", default="random,smart")
    p.add_argument("--reward", default=REWARD)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    seeds = [demo.EVAL_SEED_BASE + k for k in range(args.episodes)]
    choosers = {"random": demo.random_chooser(0), "smart": smart_chooser()}
    summary = {"seeds": f"{seeds[0]}..{seeds[-1]}", "reward": args.reward, "agents": {}}
    for name in args.agents.split(","):
        t0 = time.perf_counter()
        results = demo.run_episodes(choosers[name], seeds, reward=args.reward)
        ante = np.array([r.ante_reached for r in results], float)
        blinds = np.array([r.blinds_beaten for r in results], float)
        won = np.array([r.won for r in results], float)
        stats = {
            "episodes": len(results),
            "ante_mean": ante.mean(), "ante_std": ante.std(ddof=1), "ante_max": ante.max(),
            "blinds_mean": blinds.mean(), "blinds_std": blinds.std(ddof=1),
            "win_rate": won.mean(),
            "reward_mean": float(np.mean([r.reward for r in results])),
            "length_mean": float(np.mean([r.length for r in results])),
            "seconds": time.perf_counter() - t0,
        }
        summary["agents"][name] = stats
        print(
            f"{name:7s} ante {stats['ante_mean']:.2f} ± {stats['ante_std']:.2f} (max {stats['ante_max']:.0f}) | "
            f"blinds {stats['blinds_mean']:.2f} ± {stats['blinds_std']:.2f} | "
            f"win {100 * stats['win_rate']:.1f}% | len {stats['length_mean']:.0f} | {stats['seconds']:.0f}s",
            flush=True,
        )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
