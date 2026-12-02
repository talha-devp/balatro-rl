"""Approximate (linear, feature-based) Q-learning for Balatro.

    uv run python scripts/train_approx_q.py --episodes 5000 --run-name hand-seed0 --seed 0
    uv run python scripts/train_approx_q.py --episodes 5000 --learn-shop --run-name shop-seed0
    uv run python scripts/train_approx_q.py --episodes 5000 --learn-shop --shaping 0.3 --run-name shaped-seed0

One or two linear learners (see approxq_agent.py): the hand learner always (which cards to play or
discard); with --learn-shop also a shop learner (buy/sell a joker, reroll, leave). The smart agent
takes every other decision. Each learner runs its own TD chain over its own decision points:

    Q_w(s, a) = w . f(s, a)
    delta     = r + F(s, s') + gamma * max_{a' in A(s')} Q_w(s', a') - Q_w(s, a)
    w        <- w + alpha * delta * f(s, a)

r is the env reward collected between the learner's decision at s and its next decision s'
(0 future term when the episode ends). F is potential-based shaping on the shop learner's chain only,
F = gamma*Phi(s') - Phi(s), Phi(s) = --shaping * (phi(s) - phi(s_0)) (build power gained since the
start of the run), Phi(terminal) = 0; --shaping 0 turns it off.
Exploration: epsilon-greedy over the learner's legal actions, epsilon decaying linearly.

Writes runs/approxq/<run>/: config.json, progress.csv, eval.csv, weights_best.json, weights_final.json
(and weights_ep<N>.json for every episode N listed in --snapshots).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from approxq_agent import HAND_FEATURES, SHOP_FEATURES, HybridAgent, make_reward, phi, step  # noqa: E402

import balatro_sb3 as demo  # noqa: E402  (path added by approxq_agent)
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter  # noqa: E402

REWARD = "shaped:loss=0,score_progress=0.1,blind_beaten=0.5,boss_beaten=0.3"
VALIDATION_SEED_BASE = 20_000_000


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--episodes", type=int, default=5_000)
    p.add_argument("--learn-shop", action="store_true", help="also learn the shop (jokers, rerolls)")
    p.add_argument("--shop-scope", choices=("jokers", "full"), default="jokers",
                   help="jokers: buy/sell jokers, reroll, leave; full: also planets, booster packs, vouchers")
    p.add_argument("--init-from", default=None, help="run dir whose weights_best.json initialises the learners")
    p.add_argument("--freeze-hand", action="store_true", help="keep the hand weights fixed (greedy, no updates)")
    p.add_argument("--sim-greedy", type=float, default=None,
                   help="model-based joker buying with this sim_gain threshold (needs --sim-jokers)")
    p.add_argument("--sim-replace", type=float, default=None,
                   help="model-based joker replacement threshold when slots are full (needs --sim-greedy)")
    p.add_argument("--sim-jokers", type=int, default=0,
                   help="sampled hands for the simulation-based joker value feature (0 = off)")
    p.add_argument("--shaping", type=float, default=0.0, help="lambda of the potential Phi = lambda*phi; 0 = off")
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--alpha-decay", type=float, default=0.0,
                   help="K > 0: alpha_t = alpha * K / (K + t), t = the learner's update count (0 = constant alpha)")
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--eps-start", type=float, default=0.5)
    p.add_argument("--eps-end", type=float, default=0.02)
    p.add_argument("--eps-fraction", type=float, default=0.5)
    p.add_argument("--reward", default=REWARD, help='"blinds" (+1 per blind beaten) or a Jackdaw reward spec')
    p.add_argument("--scorer", choices=("preview", "estimate"), default="preview",
                   help="how hand features score a play: engine preview (exact) or the smart agent's estimate")
    p.add_argument("--full-actions", action="store_true",
                   help="consider every legal play/discard, not only the env table's sample of 200")
    p.add_argument("--lookahead", type=int, default=0, help="Monte Carlo samples per discard (0 = off)")
    p.add_argument("--explore", choices=("random", "smart"), default="random",
                   help="exploratory action: uniform random, or the smart agent's choice (Q-learning is off-policy)")
    p.add_argument("--max-steps", type=int, default=2_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-dir", default="runs/approxq")
    p.add_argument("--run-name", default=None)
    p.add_argument("--eval-every", type=int, default=500, help="episodes between validation runs")
    p.add_argument("--eval-episodes", type=int, default=64)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--snapshots", default="",
                   help="comma-separated episodes at which to also save weights_ep<N>.json (e.g. for videos of early training)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    run_dir = ROOT / args.run_dir / (args.run_name or time.strftime(f"seed{args.seed}-%Y%m%d-%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(
        {**vars(args), "hand_features": HAND_FEATURES, "shop_features": SHOP_FEATURES if args.learn_shop else None},
        indent=2) + "\n")

    w_hand = np.zeros(len(HAND_FEATURES))
    w_shop = np.zeros(len(SHOP_FEATURES)) if args.learn_shop else None
    if args.init_from:
        init = json.loads((Path(args.init_from) / "weights_best.json").read_text())
        init_hand = init["hand"] if "hand" in init else init
        w_hand[:] = [init_hand.get(n, 0.0) for n in HAND_FEATURES]
        if w_shop is not None and init.get("shop"):
            w_shop[:] = [init["shop"].get(n, 0.0) for n in SHOP_FEATURES]
    agent = HybridAgent(w_hand, w_shop, rng, scorer=args.scorer, full_actions=args.full_actions,
                        lookahead=args.lookahead, shop_scope=args.shop_scope, sim_jokers=args.sim_jokers)
    agent.sim_greedy, agent.sim_replace = args.sim_greedy, args.sim_replace
    env = BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=make_reward(args.reward),
                              max_steps=args.max_steps, seed_prefix=f"TRAIN{args.seed}")

    prog_f = open(run_dir / "progress.csv", "w", newline="")
    prog = csv.writer(prog_f)
    prog.writerow(["episodes", "timesteps", "blinds_beaten", "ante_reached", "win_rate", "ep_reward", "epsilon",
                   "abs_td_hand", "abs_td_shop", "jokers_bought", "fps"])
    eval_f = open(run_dir / "eval.csv", "w", newline="")
    evw = csv.writer(eval_f)
    evw.writerow(["episodes", "timesteps", "blinds_beaten", "ante_reached", "win_rate", "reward", "length"])

    recent = deque(maxlen=500)
    tds = {"hand": deque(maxlen=5000), "shop": deque(maxlen=5000)}
    steps, best = 0, -np.inf
    updates = {"hand": 0, "shop": 0}
    snapshots = {int(e) for e in args.snapshots.split(",") if e.strip()}
    start = time.perf_counter()

    def weights_dict():
        return {"hand": dict(zip(HAND_FEATURES, map(float, w_hand))),
                "shop": dict(zip(SHOP_FEATURES, map(float, w_shop))) if w_shop is not None else None}

    def save_weights(name):
        (run_dir / name).write_text(json.dumps(weights_dict(), indent=2) + "\n")

    def evaluate(ep):
        seeds = [VALIDATION_SEED_BASE + k for k in range(args.eval_episodes)]
        # the metrics (blinds, ante) do not depend on the reward; the eval env uses the standard one
        s = agent.evaluate(seeds, max_steps=args.max_steps)
        evw.writerow([ep, steps, s["blinds_beaten"], s["ante_reached"], s["win_rate"], s["reward"], s["length"]])
        eval_f.flush()
        print(f"[eval @ {steps:,}] {demo.format_summary(s)}  (episode {ep:,})", flush=True)
        return s["blinds_beaten"]

    def td_update(learner, pending, X_next, Phi_next):
        """pending = (f(s,a), reward since s, Phi(s)); X_next None at the end of the episode."""
        if learner == "hand" and args.freeze_hand:
            return
        f_prev, r_acc, Phi_prev = pending
        w = agent.w[learner]
        future = 0.0 if X_next is None else args.gamma * float(np.max(X_next @ w))
        shaping = (0.0 if X_next is None else args.gamma * Phi_next) - Phi_prev
        delta = r_acc + shaping + future - float(f_prev @ w)
        updates[learner] += 1
        alpha = args.alpha * args.alpha_decay / (args.alpha_decay + updates[learner]) if args.alpha_decay else args.alpha
        w += alpha * delta * f_prev
        tds[learner].append(abs(delta))

    try:
        for ep in range(args.episodes):
            if ep in snapshots:
                save_weights(f"weights_ep{ep}.json")
            if ep % args.eval_every == 0:
                score = evaluate(ep)
                if score > best:
                    best = score
                    save_weights("weights_best.json")
            eps = args.eps_start + min(1.0, ep / (args.eps_fraction * args.episodes)) * (args.eps_end - args.eps_start)
            env.reset()
            phi0 = phi(env.game.hand_levels, env.game.jokers)
            pending = {"hand": None, "shop": None}
            ep_ret, done, info, bought = 0.0, False, {}, 0
            while not done:
                smart_action, dec = agent.decision(env)
                if dec is not None:
                    learner, legal, X = dec
                    Phi = (args.shaping * (phi(env.game.hand_levels, env.game.jokers) - phi0)
                           if args.shaping and learner == "shop" else 0.0)
                    if pending[learner] is not None:
                        td_update(learner, pending[learner], X, Phi)
                    guide = agent.guide_row(env, legal) if args.explore == "smart" else None
                    k = agent.pick(learner, X, 0.0 if (learner == "hand" and args.freeze_hand) else eps, guide)
                    action = legal[k]
                    pending[learner] = (X[k].astype(np.float64), 0.0, Phi)
                    if learner == "shop" and env._action_table[int(action)].action_type == 8:
                        bought += 1
                else:
                    action = int(smart_action)
                _, r, term, trunc, info = step(env, action)
                steps += 1
                ep_ret += r
                done = term or trunc
                for name, p in pending.items():
                    if p is not None:
                        pending[name] = (p[0], p[1] + r, p[2])
            for name, p in pending.items():
                if p is not None:
                    td_update(name, p, None, 0.0)
            recent.append((info.get("balatro/rounds_beaten", 0), info.get("balatro/ante_reached", 1),
                           info.get("balatro/won", False), ep_ret, bought))
            if (ep + 1) % args.log_every == 0:
                r_ = np.array(recent, float)
                fps = steps / (time.perf_counter() - start)
                td_h = float(np.mean(tds["hand"])) if tds["hand"] else 0.0
                td_s = float(np.mean(tds["shop"])) if tds["shop"] else 0.0
                prog.writerow([ep + 1, steps, r_[:, 0].mean(), r_[:, 1].mean(), r_[:, 2].mean(), r_[:, 3].mean(),
                               eps, td_h, td_s, r_[:, 4].mean(), fps])
                prog_f.flush()
                print(f"ep={ep + 1:,} t={steps:,} blinds={r_[:, 0].mean():.2f} ante={r_[:, 1].mean():.2f} "
                      f"eps={eps:.3f} |td| hand={td_h:.3f} shop={td_s:.3f} jokers/ep={r_[:, 4].mean():.2f} "
                      f"fps={fps:,.0f}", flush=True)
                if (run_dir / "STOP").exists():
                    print("[stop] STOP file found", flush=True)
                    break
        if evaluate(args.episodes) > best:
            save_weights("weights_best.json")
    finally:
        save_weights("weights_final.json")
        prog_f.close()
        eval_f.close()
        print("weights:", json.dumps(weights_dict()), flush=True)
        print(f"{steps:,} steps in {(time.perf_counter() - start) / 60:.1f} min; saved {run_dir}", flush=True)


if __name__ == "__main__":
    main()
