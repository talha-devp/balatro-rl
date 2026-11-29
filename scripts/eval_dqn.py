"""Evaluate a DQN model (from train_dqn.py) greedily on the test seeds used for every agent.

    uv run python scripts/eval_dqn.py runs/dqn/<run>/final_model.pt --episodes 200 --out results/<run>/eval_dqn.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "jackdaw_examples"))
import balatro_sb3 as demo  # noqa: E402


def load(path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state, keys = ckpt["q"], ckpt["obs_keys"]
    linear = sorted(k for k in state if k.endswith(".weight"))
    sizes = [state[linear[0]].shape[1]] + [state[k].shape[0] for k in linear]
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    q = nn.Sequential(*layers)
    q.load_state_dict(state)
    q.eval()
    return q, keys, ckpt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    q, keys, ckpt = load(Path(args.model))
    reward = ckpt["args"]["reward"]

    def choose(envs, obs, masks):
        n = obs["global"].shape[0]
        x = np.concatenate([obs[k].reshape(n, -1) for k in keys], axis=1).astype(np.float32)
        x = np.sign(x) * np.log1p(np.abs(x))
        with torch.no_grad():
            qv = q(torch.from_numpy(x)).numpy()
        qv[~masks] = -np.inf
        return [int(a) for a in qv.argmax(axis=1)]

    seeds = [demo.EVAL_SEED_BASE + k for k in range(args.episodes)]
    t0 = time.perf_counter()
    res = demo.run_episodes(choose, seeds, reward=reward, max_steps=ckpt["args"]["max_steps"])
    blinds = np.array([r.blinds_beaten for r in res], float)
    ante = np.array([r.ante_reached for r in res], float)
    stats = {
        "model": args.model, "model_timesteps": ckpt["timesteps"], "episodes": len(res),
        "ante_mean": ante.mean(), "ante_std": ante.std(ddof=1), "ante_max": ante.max(),
        "blinds_mean": blinds.mean(), "blinds_std": blinds.std(ddof=1),
        "blinds_sem": blinds.std(ddof=1) / np.sqrt(len(blinds)),
        "win_rate": float(np.mean([r.won for r in res])),
        "reward_mean": float(np.mean([r.reward for r in res])),
        "length_mean": float(np.mean([r.length for r in res])),
        "seconds": time.perf_counter() - t0,
    }
    print(f"dqn_greedy  ante {stats['ante_mean']:.2f} (max {stats['ante_max']:.0f}) | "
          f"blinds {stats['blinds_mean']:.2f} ± {stats['blinds_sem']:.2f} (sem), std {stats['blinds_std']:.2f} | "
          f"win {100 * stats['win_rate']:.1f}% | len {stats['length_mean']:.0f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(stats, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
