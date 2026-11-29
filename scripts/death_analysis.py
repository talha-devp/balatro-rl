"""Where do runs end? For each test seed, record the blind that ended the run and how far short it fell.

    uv run python scripts/death_analysis.py --agent smart --episodes 200
    uv run python scripts/death_analysis.py --agent approxq=runs/approxq/shop-5k-seed0 --episodes 200

Reports, per agent: the share of runs lost on small / big / boss blinds per ante, the boss blinds
that end the most runs, the mean fraction of the blind's chips reached on the losing blind, and
the jokers held / best hand level at that point.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shop_stats import REWARD, make_chooser  # noqa: E402
from approxq_agent import step  # noqa: E402

import balatro_sb3 as demo  # noqa: E402


def run(choose, seed):
    env = demo.make_env(reward=REWARD)
    obs, _ = env.reset(seed=seed)
    done, info, last = False, {}, None
    while not done:
        g = env.game
        if g.blind is not None:
            last = {"ante": g.ante, "blind": g.blind.key, "boss": g.blind.boss, "need": g.blind.chips,
                    "chips": g.chips, "jokers": len(g.jokers),
                    "max_level": max((lv.level for lv in g.hand_levels.values()), default=1),
                    "dollars": g.dollars}
        batch = {k: v[None] for k, v in obs.items()}
        obs, _, term, trunc, info = step(env, choose([env], batch, env.action_masks()[None])[0])
        done = term or trunc
        g = env.game
        if last is not None and g.blind is not None and g.blind.key == last["blind"]:
            last["chips"] = g.chips  # include the step's own score (the losing hand)
    return {**(last or {}), "blinds_beaten": info.get("balatro/rounds_beaten", 0), "won": info.get("balatro/won", False)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", required=True)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    choose = make_chooser(a.agent)
    rows = [run(choose, demo.EVAL_SEED_BASE + k) for k in range(a.episodes)]
    lost = [r for r in rows if not r["won"]]
    where = Counter((r["ante"], "boss" if r["boss"] else r["blind"].replace("bl_", "")) for r in lost)
    bosses = Counter(r["blind"] for r in lost if r["boss"])
    frac = np.array([min(r["chips"] / max(r["need"], 1), 1.0) for r in lost])
    print(f"agent {a.agent}: {len(rows)} runs, mean blinds {np.mean([r['blinds_beaten'] for r in rows]):.2f}")
    print("lost on (ante, blind): " + ", ".join(f"{k[0]}-{k[1]} {v}" for k, v in sorted(where.items())))
    print("bosses that ended runs: " + ", ".join(f"{k} {v}" for k, v in bosses.most_common(8)))
    print(f"chips reached on the losing blind: mean {frac.mean():.2f} of the target, "
          f"{np.mean(frac < 0.5):.0%} under half")
    print(f"at the loss: jokers {np.mean([r['jokers'] for r in lost]):.2f}, max hand level "
          f"{np.mean([r['max_level'] for r in lost]):.2f}, dollars {np.mean([r['dollars'] for r in lost]):.1f}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
