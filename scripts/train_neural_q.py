"""Candidate-conditioned neural Q-learning (a small DQN) for Balatro's in-round decisions.

    uv run python scripts/train_neural_q.py --episodes 1500 --full-actions --lookahead 6 --run-name nq-seed0

Same decisions, candidates and features as the linear learner (approxq_agent.py), but

    Q_theta(s, a) = MLP_theta( f(s, a) )          f = the hand features of candidate a

instead of w . f(s, a). Because the network scores each candidate from its own description,
action identity is never an index into a table (the problem the index-based DQN has).

DQN ingredients (Mnih et al. 2015):
- experience replay: transitions (f(s,a), r, done, F(s')) where F(s') holds the features of the
  next decision's candidates. To bound memory only the K best candidates of s' (by the online
  network when stored) are kept; the target maximises over those.
- target network Q_theta-, copied from the online network every --target-update gradient steps.
- Double DQN target: y = r + gamma * Q_theta-(s', argmax_{a' in F(s')} Q_theta(s', a')), 0 if done.
- loss: Huber(Q_theta(s, a) - y), Adam.
Exploration: epsilon-greedy where the exploratory action is the smart agent's choice (as for the
linear learner, Q-learning is off-policy). Shop and other decisions: smart agent.

Writes runs/neuralq/<run>/: config.json, progress.csv, eval.csv, model_best.pt, model_final.pt.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--episodes", type=int, default=1_500)
    p.add_argument("--full-actions", action="store_true")
    p.add_argument("--lookahead", type=int, default=0)
    p.add_argument("--net", default="64,64", help="hidden layer sizes")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--buffer-size", type=int, default=50_000)
    p.add_argument("--top-k", type=int, default=16, help="next-state candidates kept per transition")
    p.add_argument("--learning-starts", type=int, default=1_000, help="transitions before updates")
    p.add_argument("--updates-per-decision", type=int, default=1)
    p.add_argument("--target-update", type=int, default=1_000, help="gradient steps between target syncs")
    p.add_argument("--eps-start", type=float, default=0.5)
    p.add_argument("--eps-end", type=float, default=0.02)
    p.add_argument("--eps-fraction", type=float, default=0.5)
    p.add_argument("--reward", default="blinds")
    p.add_argument("--max-steps", type=int, default=2_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--run-dir", default="runs/neuralq")
    p.add_argument("--run-name", default=None)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-episodes", type=int, default=64)
    p.add_argument("--log-every", type=int, default=50)
    return p.parse_args(argv)


def build_mlp(n_in, hidden):
    import torch.nn as nn
    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def main(argv=None):
    args = parse_args(argv)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(args.threads)
    import numpy as np
    import torch
    import torch.nn.functional as F

    from approxq_agent import HAND_FEATURES, HybridAgent, make_reward, step
    from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter
    import balatro_sb3 as demo

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    run_dir = ROOT / args.run_dir / (args.run_name or time.strftime(f"seed{args.seed}-%Y%m%d-%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**vars(args), "hand_features": HAND_FEATURES,
                                                     "scorer": "preview"}, indent=2) + "\n")

    n_f = len(HAND_FEATURES)
    hidden = [int(h) for h in args.net.split(",")]
    q, q_target = build_mlp(n_f, hidden), build_mlp(n_f, hidden)
    q_target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=args.lr)

    class NeuralAgent(HybridAgent):
        """HybridAgent whose hand learner scores candidates with the network."""

        def pick(self, learner, X, eps, guide=None):
            if self.rng.random() < eps:
                return guide if guide is not None else int(self.rng.integers(len(X)))
            with torch.no_grad():
                return int(q(torch.from_numpy(np.asarray(X, np.float32))).squeeze(1).argmax())

    agent = NeuralAgent(np.zeros(n_f), None, rng, scorer="preview", full_actions=args.full_actions,
                        lookahead=args.lookahead)
    env = BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=make_reward(args.reward),
                              max_steps=args.max_steps, seed_prefix=f"TRAIN{args.seed}")

    # replay buffer
    cap, K = args.buffer_size, args.top_k
    B_f = np.zeros((cap, n_f), np.float32)
    B_r = np.zeros(cap, np.float32)
    B_d = np.zeros(cap, np.float32)
    B_next = np.zeros((cap, K, n_f), np.float32)
    B_mask = np.zeros((cap, K), bool)
    ptr = size = 0

    def store(f, r, done, X_next):
        nonlocal ptr, size
        B_f[ptr], B_r[ptr], B_d[ptr] = f, r, float(done)
        B_mask[ptr] = False
        if X_next is not None and len(X_next):
            with torch.no_grad():
                scores = q(torch.from_numpy(np.asarray(X_next, np.float32))).squeeze(1).numpy()
            keep = np.argsort(-scores)[:K]
            B_next[ptr, :len(keep)] = X_next[keep]
            B_mask[ptr, :len(keep)] = True
        ptr = (ptr + 1) % cap
        size = min(size + 1, cap)

    n_updates = 0
    losses = deque(maxlen=1000)

    def update():
        nonlocal n_updates
        idx = rng.integers(0, size, args.batch_size)
        f = torch.from_numpy(B_f[idx])
        r = torch.from_numpy(B_r[idx])
        d = torch.from_numpy(B_d[idx])
        nxt = torch.from_numpy(B_next[idx])            # (B, K, n_f)
        m = torch.from_numpy(B_mask[idx])              # (B, K)
        with torch.no_grad():
            q_on = q(nxt).squeeze(-1).masked_fill(~m, -torch.inf)
            a2 = q_on.argmax(1, keepdim=True)
            q_tg = q_target(nxt).squeeze(-1).gather(1, a2).squeeze(1)
            has_next = m.any(1)
            q_tg = torch.where(has_next, q_tg, torch.zeros_like(q_tg))
            y = r + args.gamma * (1 - d) * q_tg
        loss = F.smooth_l1_loss(q(f).squeeze(1), y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q.parameters(), 10.0)
        opt.step()
        n_updates += 1
        if n_updates % args.target_update == 0:
            q_target.load_state_dict(q.state_dict())
        losses.append(loss.item())

    prog_f = open(run_dir / "progress.csv", "w", newline="")
    prog = csv.writer(prog_f)
    prog.writerow(["episodes", "timesteps", "blinds_beaten", "ante_reached", "win_rate", "ep_reward", "epsilon", "loss", "fps"])
    eval_f = open(run_dir / "eval.csv", "w", newline="")
    evw = csv.writer(eval_f)
    evw.writerow(["episodes", "timesteps", "blinds_beaten", "ante_reached", "win_rate", "reward", "length"])

    def save(name):
        torch.save({"q": q.state_dict(), "net": hidden, "features": HAND_FEATURES, "args": vars(args)}, run_dir / name)

    def evaluate(ep):
        seeds = [20_000_000 + k for k in range(args.eval_episodes)]  # validation seeds
        s = agent.evaluate(seeds, max_steps=args.max_steps)
        evw.writerow([ep, steps, s["blinds_beaten"], s["ante_reached"], s["win_rate"], s["reward"], s["length"]])
        eval_f.flush()
        print(f"[eval @ {steps:,}] {demo.format_summary(s)}  (episode {ep:,})", flush=True)
        return s["blinds_beaten"]

    recent = deque(maxlen=500)
    steps, best = 0, -np.inf
    start = time.perf_counter()
    try:
        for ep in range(args.episodes):
            if ep % args.eval_every == 0:
                score = evaluate(ep)
                if score > best:
                    best = score
                    save("model_best.pt")
            eps = args.eps_start + min(1.0, ep / (args.eps_fraction * args.episodes)) * (args.eps_end - args.eps_start)
            env.reset()
            pending = None  # (f(s,a), reward since)
            ep_ret, done, info = 0.0, False, {}
            while not done:
                smart_action, dec = agent.decision(env)
                if dec is not None:
                    _, legal, X = dec
                    if pending is not None:
                        store(pending[0], pending[1], False, X)
                    k = agent.pick("hand", X, eps, agent.guide_row(env, legal))
                    action = legal[k]
                    pending = (X[k], 0.0)
                    if size >= args.learning_starts:
                        for _ in range(args.updates_per_decision):
                            update()
                else:
                    action = int(smart_action)
                _, r, term, trunc, info = step(env, action)
                steps += 1
                ep_ret += r
                done = term or trunc
                if pending is not None:
                    pending = (pending[0], pending[1] + r)
            if pending is not None:
                store(pending[0], pending[1], True, None)
            recent.append((info.get("balatro/rounds_beaten", 0), info.get("balatro/ante_reached", 1),
                           info.get("balatro/won", False), ep_ret))
            if (ep + 1) % args.log_every == 0:
                a = np.array(recent, float)
                fps = steps / (time.perf_counter() - start)
                lv = float(np.mean(losses)) if losses else 0.0
                prog.writerow([ep + 1, steps, a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean(), eps, lv, fps])
                prog_f.flush()
                print(f"ep={ep + 1:,} t={steps:,} blinds={a[:, 0].mean():.2f} ante={a[:, 1].mean():.2f} "
                      f"eps={eps:.3f} loss={lv:.4f} buffer={size:,} fps={fps:,.0f}", flush=True)
                if (run_dir / "STOP").exists():
                    print("[stop] STOP file found", flush=True)
                    break
        if evaluate(args.episodes) > best:
            save("model_best.pt")
    finally:
        save("model_final.pt")
        prog_f.close()
        eval_f.close()
        print(f"{steps:,} steps in {(time.perf_counter() - start) / 60:.1f} min; saved {run_dir}", flush=True)


if __name__ == "__main__":
    main()
