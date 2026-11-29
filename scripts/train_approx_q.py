"""Approximate (linear, feature-based) Q-learning for Balatro's in-round decisions.

    uv run python scripts/train_approx_q.py --episodes 20000 --run-name seed0 --seed 0

The learner decides which cards to play or discard (PlayHand / Discard). Every other decision
(blind selection, shop, packs, consumables, cash-out) is taken by Jackdaw's hand-written smart
agent, so the learner can be compared with the smart agent's own hand play under the same shop.

    Q_w(s, a) = w . f(s, a)
    delta     = r + gamma * max_{a' in A(s')} Q_w(s', a') - Q_w(s, a)      (0 future term at the end)
    w        <- w + alpha * delta * f(s, a)

s' is the next decision point of the learner; r is the (shaped) reward collected in between,
including the heuristic's moves. Exploration: epsilon-greedy over the legal plays/discards,
epsilon decaying linearly over --eps-fraction of the episodes.

Writes runs/approxq/<run>/: config.json, progress.csv, eval.csv, weights.json (best and final).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "jackdaw_examples"))
import balatro_sb3 as demo  # noqa: E402
from evaluate_agents import smart_chooser  # noqa: E402

from jackdaw.cli.smart_agent import _HAND_PRIORITY, _estimate_hand_score  # noqa: E402
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter  # noqa: E402

REWARD = "shaped:loss=0,score_progress=0.1,blind_beaten=0.5,boss_beaten=0.3"
VALIDATION_SEED_BASE = 20_000_000
PLAY, DISCARD = 0, 1
RANK_ORDER = {r: i for i, r in enumerate(["2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace"])}

FEATURES = [
    # play features
    "play.bias",            # 1 for a play
    "play.cover",           # min(estimated score / chips still needed, 2)
    "play.beats_blind",     # 1 if the estimated score reaches the chips still needed
    "play.hand_strength",   # hand type, 0 (High Card) .. 1 (Flush Five)
    "play.n_cards",         # cards played / 5
    "play.last_hand_short", # 1 if it is the last hand and it does not beat the blind
    "play.hands_left",      # hands left / 4, when the play does not end the round
    # discard features
    "disc.bias",            # 1 for a discard
    "disc.n_cards",         # cards discarded / 5
    "disc.best_cover",      # min(best play available now / chips needed, 2): what we give up
    "disc.breaks_best",     # share of the best play's cards that are thrown away
    "disc.flush_draw",      # most cards of one suit kept / 5
    "disc.straight_draw",   # longest run of consecutive ranks kept / 5
    "disc.rank_group",      # most cards of one rank kept / 4
    "disc.hands_left",      # hands left / 4
    "disc.discards_left",   # discards left / 4
]
F = {name: i for i, name in enumerate(FEATURES)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--episodes", type=int, default=20_000)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--eps-start", type=float, default=0.5)
    p.add_argument("--eps-end", type=float, default=0.02)
    p.add_argument("--eps-fraction", type=float, default=0.5)
    p.add_argument("--reward", default=REWARD)
    p.add_argument("--max-steps", type=int, default=2_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-dir", default="runs/approxq")
    p.add_argument("--run-name", default=None)
    p.add_argument("--eval-every", type=int, default=2_000, help="episodes between validation runs")
    p.add_argument("--eval-episodes", type=int, default=64)
    p.add_argument("--log-every", type=int, default=200)
    return p.parse_args(argv)


# --------------------------------------------------------------------------- features
def kept_shape(hand, kept):
    suits = Counter(hand[i].suit for i in kept if hand[i].suit)
    ranks = sorted({RANK_ORDER[hand[i].rank] for i in kept if hand[i].rank in RANK_ORDER})
    groups = Counter(hand[i].rank for i in kept if hand[i].rank)
    run = best = 0
    prev = None
    for r in ranks:
        run = run + 1 if prev is not None and r == prev + 1 else 1
        best, prev = max(best, run), r
    return (max(suits.values(), default=0) / 5, best / 5, max(groups.values(), default=0) / 4)


def action_features(game, table, legal_idx):
    """Feature matrix (len(legal_idx), len(FEATURES)) for the legal plays/discards."""
    hand, jokers, levels = game.hand, game.jokers, game.hand_levels
    blind = game.blind
    need = max(1.0, (blind.chips if blind else 1.0) - game.chips)
    hands, discards = game.hands_left, game.discards_left
    X = np.zeros((len(legal_idx), len(FEATURES)), np.float32)
    plays = {}
    for row, i in enumerate(legal_idx):
        fa = table[i]
        if fa.action_type != PLAY:
            continue
        cards = list(fa.card_target or ())
        htype, est = _estimate_hand_score(game, cards, hand, jokers, levels)
        plays[row] = (cards, est)
        beats = est >= need
        X[row, F["play.bias"]] = 1
        X[row, F["play.cover"]] = min(est / need, 2.0)
        X[row, F["play.beats_blind"]] = float(beats)
        X[row, F["play.hand_strength"]] = 1 - _HAND_PRIORITY.index(htype) / 11 if htype in _HAND_PRIORITY else 0
        X[row, F["play.n_cards"]] = len(cards) / 5
        X[row, F["play.last_hand_short"]] = float(hands == 1 and not beats)
        X[row, F["play.hands_left"]] = 0 if beats else (hands - 1) / 4
    best_cards, best_est = (max(plays.values(), key=lambda p: p[1]) if plays else ([], 0.0))
    if not plays:  # no play in the table (e.g. only discards listed): estimate the best play ourselves
        best_est = 0.0
    for row, i in enumerate(legal_idx):
        fa = table[i]
        if fa.action_type != DISCARD:
            continue
        cards = set(fa.card_target or ())
        kept = [k for k in range(len(hand)) if k not in cards]
        flush, straight, group = kept_shape(hand, kept)
        X[row, F["disc.bias"]] = 1
        X[row, F["disc.n_cards"]] = len(cards) / 5
        X[row, F["disc.best_cover"]] = min(best_est / need, 2.0)
        X[row, F["disc.breaks_best"]] = len(cards & set(best_cards)) / max(1, len(best_cards))
        X[row, F["disc.flush_draw"]] = flush
        X[row, F["disc.straight_draw"]] = straight
        X[row, F["disc.rank_group"]] = group
        X[row, F["disc.hands_left"]] = hands / 4
        X[row, F["disc.discards_left"]] = discards / 4
    return X


# --------------------------------------------------------------------------- agent
class HybridAgent:
    """Smart agent for everything except PlayHand/Discard, which the linear Q-function picks."""

    def __init__(self, w, rng):
        self.w, self.rng, self.smart = w, rng, smart_chooser()

    def decision(self, env):
        """None if the smart agent acts here, else (legal_idx, X) for the learner."""
        smart_action = self.smart([env], None, None)[0]
        table = env._action_table
        if table[smart_action].action_type not in (PLAY, DISCARD):
            return smart_action, None
        mask = env.action_masks()
        legal = [i for i in np.flatnonzero(mask) if table[i].action_type in (PLAY, DISCARD)]
        return None, (legal, action_features(env.game, table, legal))

    def pick(self, legal, X, eps):
        if self.rng.random() < eps:
            return self.rng.integers(len(legal))
        return int(np.argmax(X @ self.w))


def chooser(agent):
    """For demo.run_episodes: greedy hybrid policy."""
    def choose(envs, obs, masks):
        out = []
        for env in envs:
            smart_action, dec = agent.decision(env)
            if dec is None:
                out.append(int(smart_action))
            else:
                legal, X = dec
                out.append(int(legal[agent.pick(legal, X, 0.0)]))
        return out
    return choose


def main(argv=None):
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    run_dir = ROOT / args.run_dir / (args.run_name or time.strftime(f"seed{args.seed}-%Y%m%d-%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**vars(args), "features": FEATURES}, indent=2) + "\n")

    w = np.zeros(len(FEATURES), np.float64)
    agent = HybridAgent(w, rng)
    env = BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=demo.make_reward(args.reward),
                              max_steps=args.max_steps, seed_prefix=f"TRAIN{args.seed}")

    prog_f = open(run_dir / "progress.csv", "w", newline="")
    prog = csv.writer(prog_f)
    prog.writerow(["episodes", "timesteps", "blinds_beaten", "ante_reached", "win_rate", "ep_reward", "epsilon", "abs_td", "fps"])
    eval_f = open(run_dir / "eval.csv", "w", newline="")
    evw = csv.writer(eval_f)
    evw.writerow(["episodes", "timesteps", "blinds_beaten", "ante_reached", "win_rate", "reward", "length"])

    recent, tds = deque(maxlen=500), deque(maxlen=5000)
    steps, best = 0, -np.inf
    start = time.perf_counter()

    def save_weights(name):
        (run_dir / name).write_text(json.dumps(dict(zip(FEATURES, map(float, w))), indent=2) + "\n")

    def evaluate(ep):
        seeds = [VALIDATION_SEED_BASE + k for k in range(args.eval_episodes)]
        s = demo.summarize(demo.run_episodes(chooser(agent), seeds, reward=args.reward, max_steps=args.max_steps))
        evw.writerow([ep, steps, s["blinds_beaten"], s["ante_reached"], s["win_rate"], s["reward"], s["length"]])
        eval_f.flush()
        print(f"[eval @ {steps:,}] {demo.format_summary(s)}  (episode {ep:,})", flush=True)
        return s["blinds_beaten"]

    try:
        for ep in range(args.episodes):
            if ep % args.eval_every == 0:
                score = evaluate(ep)
                if score > best:
                    best = score
                    save_weights("weights_best.json")
            eps = args.eps_start + min(1.0, ep / (args.eps_fraction * args.episodes)) * (args.eps_end - args.eps_start)
            env.reset()
            pending = None  # (features of the learner's last action, reward collected since)
            ep_ret, done, info = 0.0, False, {}
            while not done:
                smart_action, dec = agent.decision(env)
                if dec is not None:
                    legal, X = dec
                    if pending is not None:  # TD update for the previous decision, s' = this state
                        f_prev, r_acc = pending
                        delta = r_acc + args.gamma * float(np.max(X @ w)) - float(f_prev @ w)
                        w += args.alpha * delta * f_prev
                        tds.append(abs(delta))
                    k = agent.pick(legal, X, eps)
                    action, pending = int(legal[k]), (X[k].astype(np.float64), 0.0)
                else:
                    action = int(smart_action)
                _, r, term, trunc, info = env.step(action)
                steps += 1
                ep_ret += r
                done = term or trunc
                if pending is not None:
                    pending = (pending[0], pending[1] + r)
            if pending is not None:  # terminal update: no future term
                f_prev, r_acc = pending
                delta = r_acc - float(f_prev @ w)
                w += args.alpha * delta * f_prev
                tds.append(abs(delta))
            recent.append((info.get("balatro/rounds_beaten", 0), info.get("balatro/ante_reached", 1),
                           info.get("balatro/won", False), ep_ret))
            if (ep + 1) % args.log_every == 0:
                r_ = np.array(recent, float)
                fps = steps / (time.perf_counter() - start)
                prog.writerow([ep + 1, steps, r_[:, 0].mean(), r_[:, 1].mean(), r_[:, 2].mean(), r_[:, 3].mean(),
                               eps, float(np.mean(tds)) if tds else 0.0, fps])
                prog_f.flush()
                print(f"ep={ep + 1:,} t={steps:,} blinds={r_[:, 0].mean():.2f} ante={r_[:, 1].mean():.2f} "
                      f"eps={eps:.3f} |td|={np.mean(tds) if tds else 0:.3f} fps={fps:,.0f}", flush=True)
                if (run_dir / "STOP").exists():
                    print("[stop] STOP file found", flush=True)
                    break
        score = evaluate(args.episodes)
        if score > best:
            save_weights("weights_best.json")
    finally:
        save_weights("weights_final.json")
        prog_f.close()
        eval_f.close()
        print("weights:", json.dumps(dict(zip(FEATURES, np.round(w, 3).tolist()))), flush=True)
        print(f"{steps:,} steps in {(time.perf_counter() - start) / 60:.1f} min; saved {run_dir}", flush=True)


if __name__ == "__main__":
    main()
