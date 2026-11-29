"""Masked Double DQN on Balatro (Jackdaw), written from scratch in PyTorch.

    uv run python scripts/train_dqn.py --timesteps 5000000 --run-name seed0 --seed 0

Method (Mnih et al. 2015, with Double DQN of van Hasselt et al. 2016), adapted to the
state-dependent legal action set A(s) given by the environment's action mask:

    behaviour policy:  epsilon-greedy over A(s) only
    target:            y = r + gamma * (1 - done) * Q_target(s', argmax_{a' in A(s')} Q_online(s', a'))
    loss:              Huber( Q_online(s, a) - y ),  minibatches from a replay buffer
    target network:    hard copy of the online network every --target-update env steps

Writes runs/dqn/<run>/: config.json, progress.csv (training), eval.csv (validation),
best_model.pt (most blinds beaten on the validation seeds), final_model.pt.
A file named STOP in the run directory ends training early (the final model is still saved).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "jackdaw_examples"))

#: Same reward as the PPO runs, so the methods are compared on one objective.
REWARD = "shaped:loss=0,score_progress=0.1,blind_beaten=0.5,boss_beaten=0.3"
#: Fixed order in which the observation's parts are flattened into one vector.
OBS_KEYS = ("global", "hand_card", "joker", "consumable", "shop_item", "pack_card", "entity_counts")
VALIDATION_SEED_BASE = 20_000_000  # same validation seeds as the PPO runs


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--timesteps", type=int, default=5_000_000, help="env steps")
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--buffer-size", type=int, default=300_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-fraction", type=float, default=0.2, help="share of training to decay epsilon over")
    p.add_argument("--learning-starts", type=int, default=50_000, help="env steps before updates start")
    p.add_argument("--gradient-steps", type=int, default=1, help="updates per vector-env step")
    p.add_argument("--target-update", type=int, default=20_000, help="env steps between target syncs")
    p.add_argument("--no-double", action="store_true", help="plain DQN target instead of Double DQN")
    p.add_argument("--net", default="256,256")
    p.add_argument("--reward", default=REWARD)
    p.add_argument("--max-steps", type=int, default=2_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4, help="torch threads")
    p.add_argument("--env-threads", type=int, default=2)
    p.add_argument("--run-dir", default="runs/dqn")
    p.add_argument("--run-name", default=None)
    p.add_argument("--eval-freq", type=int, default=500_000)
    p.add_argument("--eval-episodes", type=int, default=64)
    p.add_argument("--log-freq", type=int, default=50_000)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(args.threads)

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from gymnasium.vector import AutoresetMode

    import balatro_sb3 as demo
    from jackdaw.env import BalatroVectorEnv

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    run_dir = ROOT / args.run_dir / (args.run_name or time.strftime(f"seed{args.seed}-%Y%m%d-%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    # ---------------------------------------------------------------- observation encoding
    def flatten(obs: dict) -> np.ndarray:
        """Batch dict observation -> (n, D) float32, with symlog(x) = sign(x) log(1 + |x|)
        to squash large raw quantities (chips, money) without hand-tuned scaling."""
        n = obs["global"].shape[0]
        x = np.concatenate([obs[k].reshape(n, -1) for k in OBS_KEYS], axis=1).astype(np.float32)
        return np.sign(x) * np.log1p(np.abs(x))

    venv = BalatroVectorEnv(
        args.n_envs,
        reward_fn=demo.make_reward(args.reward),
        max_steps=args.max_steps,
        seed_prefix=f"TRAIN{args.seed}",
        num_threads=args.env_threads,
        autoreset_mode=AutoresetMode.SAME_STEP,
    )
    obs_dict, _ = venv.reset(seed=[args.seed * 10_000 + i for i in range(args.n_envs)])
    obs = flatten(obs_dict)
    mask = venv.action_masks()
    obs_dim, n_actions = obs.shape[1], mask.shape[1]

    # ---------------------------------------------------------------- Q network
    hidden = [int(h) for h in args.net.split(",")]

    def make_q() -> nn.Module:
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, n_actions))
        return nn.Sequential(*layers)

    q = make_q()
    q_target = make_q()
    q_target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=args.lr)

    # ---------------------------------------------------------------- replay buffer
    cap = args.buffer_size
    B_obs = np.zeros((cap, obs_dim), np.float16)
    B_next = np.zeros((cap, obs_dim), np.float16)
    B_next_mask = np.zeros((cap, n_actions), bool)
    B_act = np.zeros(cap, np.int64)
    B_rew = np.zeros(cap, np.float32)
    B_done = np.zeros(cap, np.float32)
    ptr, size = 0, 0

    def epsilon(t: int) -> float:
        frac = min(1.0, t / (args.eps_fraction * args.timesteps))
        return args.eps_start + frac * (args.eps_end - args.eps_start)

    def greedy(x: np.ndarray, m: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            qv = q(torch.from_numpy(x)).numpy()
        qv[~m] = -np.inf
        return qv.argmax(axis=1)

    def update() -> float:
        idx = rng.integers(0, size, args.batch_size)
        s = torch.from_numpy(B_obs[idx].astype(np.float32))
        s2 = torch.from_numpy(B_next[idx].astype(np.float32))
        m2 = torch.from_numpy(B_next_mask[idx])
        a = torch.from_numpy(B_act[idx])
        r = torch.from_numpy(B_rew[idx])
        d = torch.from_numpy(B_done[idx])
        with torch.no_grad():
            q_next_target = q_target(s2)
            if args.no_double:
                best = q_next_target.masked_fill(~m2, -torch.inf).max(1).values
            else:
                a2 = q(s2).masked_fill(~m2, -torch.inf).argmax(1, keepdim=True)
                best = q_next_target.gather(1, a2).squeeze(1)
            best = torch.where(torch.isfinite(best), best, torch.zeros_like(best))
            y = r + args.gamma * (1.0 - d) * best
        q_sa = q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q_sa, y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(q.parameters(), 10.0)
        opt.step()
        return loss.item()

    # ---------------------------------------------------------------- evaluation
    def evaluate() -> dict:
        def choose(envs, obs_b, masks):
            return [int(a) for a in greedy(flatten(obs_b), masks)]

        seeds = [VALIDATION_SEED_BASE + k for k in range(args.eval_episodes)]
        res = demo.run_episodes(choose, seeds, reward=args.reward, max_steps=args.max_steps)
        return demo.summarize(res)

    prog_f = open(run_dir / "progress.csv", "w", newline="")
    prog = csv.writer(prog_f)
    prog.writerow(["timesteps", "episodes", "blinds_beaten", "ante_reached", "win_rate", "ep_reward", "ep_len", "epsilon", "loss", "fps"])
    eval_f = open(run_dir / "eval.csv", "w", newline="")
    evw = csv.writer(eval_f)
    evw.writerow(["timesteps", "blinds_beaten", "ante_reached", "win_rate", "reward", "length"])

    recent = deque(maxlen=500)  # (blinds, ante, won, return, length) of finished episodes
    ep_ret = np.zeros(args.n_envs)
    ep_len = np.zeros(args.n_envs, int)
    losses: deque = deque(maxlen=1000)
    episodes, best_blinds = 0, -np.inf
    t, next_log, next_eval, next_target = 0, 0, 0, args.target_update
    start = time.perf_counter()

    def save(name: str):
        torch.save({"q": q.state_dict(), "obs_keys": OBS_KEYS, "net": hidden, "timesteps": t, "args": vars(args)}, run_dir / name)

    try:
        while t < args.timesteps:
            if t >= next_eval:
                next_eval += args.eval_freq
                s = evaluate()
                evw.writerow([t, s["blinds_beaten"], s["ante_reached"], s["win_rate"], s["reward"], s["length"]])
                eval_f.flush()
                print(f"[eval @ {t:,}] {demo.format_summary(s)}", flush=True)
                if s["blinds_beaten"] > best_blinds:
                    best_blinds = s["blinds_beaten"]
                    save("best_model.pt")

            # act: epsilon-greedy restricted to legal actions
            actions = greedy(obs, mask)
            explore = rng.random(args.n_envs) < epsilon(t)
            for i in np.flatnonzero(explore):
                actions[i] = rng.choice(np.flatnonzero(mask[i]))

            next_dict, rew, term, trunc, info = venv.step(actions)
            next_obs = flatten(next_dict)
            next_mask = venv.action_masks()
            done = term | trunc

            # store transitions; an ended episode's s' is info["final_obs"] (not bootstrapped)
            stored_next = next_obs.copy()
            if done.any():
                for i in np.flatnonzero(done):
                    fo = info["final_obs"][i]
                    stored_next[i] = flatten({k: v[None] for k, v in fo.items()})[0]
            # (for an ended episode next_mask is already the next episode's; unused since done=1)
            rows = (ptr + np.arange(args.n_envs)) % cap
            B_obs[rows], B_next[rows], B_next_mask[rows] = obs, stored_next, next_mask
            B_act[rows], B_rew[rows], B_done[rows] = actions, rew, done
            ptr = (ptr + args.n_envs) % cap
            size = min(size + args.n_envs, cap)

            ep_ret += rew
            ep_len += 1
            if done.any():
                fin = info["final_info"]
                for i in np.flatnonzero(done):
                    recent.append((fin["balatro/rounds_beaten"][i], fin["balatro/ante_reached"][i],
                                   fin["balatro/won"][i], ep_ret[i], ep_len[i]))
                    ep_ret[i], ep_len[i] = 0.0, 0
                    episodes += 1

            obs, mask = next_obs, next_mask
            t += args.n_envs

            if t >= args.learning_starts:
                for _ in range(args.gradient_steps):
                    losses.append(update())
            if t >= next_target:
                next_target += args.target_update
                q_target.load_state_dict(q.state_dict())

            if t >= next_log:
                next_log += args.log_freq
                fps = t / (time.perf_counter() - start)
                if recent:
                    r = np.array(recent, float)
                    row = [t, episodes, r[:, 0].mean(), r[:, 1].mean(), r[:, 2].mean(), r[:, 3].mean(), r[:, 4].mean()]
                else:
                    row = [t, episodes, 0, 0, 0, 0, 0]
                row += [epsilon(t), float(np.mean(losses)) if losses else 0.0, fps]
                prog.writerow(row)
                prog_f.flush()
                print(f"t={t:,} ep={episodes} blinds={row[2]:.2f} ante={row[3]:.2f} eps={row[7]:.3f} "
                      f"loss={row[8]:.4f} fps={fps:,.0f}", flush=True)
                if (run_dir / "STOP").exists():
                    print("[stop] STOP file found", flush=True)
                    break
    finally:
        save("final_model.pt")
        prog_f.close()
        eval_f.close()
        venv.close()
        print(f"{t:,} steps in {(time.perf_counter() - start) / 60:.1f} min; saved {run_dir}", flush=True)


if __name__ == "__main__":
    main()
