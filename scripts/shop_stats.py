"""Play the test seeds with several agents and report what they do in the shop.

    uv run python scripts/shop_stats.py --episodes 200 --out results/shop_stats.json \
        --agent random --agent smart \
        --agent ppo=runs/ppo/local-test-seed0/final_model.zip \
        --agent dqn=runs/dqn/local-5M-seed0/best_model.pt \
        --agent approxq=runs/approxq/local-5k-seed0

Per agent, mean over the episodes: blinds beaten, ante reached, shop visits, jokers bought
(jokers gained in the shop or from packs), money spent in the shop, rerolls, jokers sold,
booster packs opened, vouchers redeemed, jokers held at the end, and the most bought jokers.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from approxq_agent import load_agent, step  # noqa: E402  (also puts the Jackdaw examples on sys.path)

import balatro_sb3 as demo  # noqa: E402
from evaluate_agents import smart_chooser  # noqa: E402
from jackdaw.engine.actions import GamePhase  # noqa: E402

REWARD = "shaped:loss=0,score_progress=0.1,blind_beaten=0.5,boss_beaten=0.3"
TYPE = {5: "rerolls", 9: "jokers_sold", 12: "vouchers", 13: "packs_opened"}


def load_neural_agent(run_dir: str, which: str = ""):
    """A HybridAgent whose hand decisions come from a trained candidate-conditioned Q-network
    (train_neural_q.py); `which` is "best" (default) or "final"."""
    import json

    import torch
    from approxq_agent import HAND_FEATURES, HybridAgent
    from train_neural_q import build_mlp

    ckpt = torch.load(Path(run_dir) / f"model_{which or 'best'}.pt", map_location="cpu", weights_only=False)
    q = build_mlp(len(HAND_FEATURES), ckpt["net"])
    q.load_state_dict(ckpt["q"])
    q.eval()
    config = json.loads((Path(run_dir) / "config.json").read_text())

    class NeuralAgent(HybridAgent):
        def pick(self, learner, X, eps, guide=None):
            with torch.no_grad():
                return int(q(torch.from_numpy(np.asarray(X, np.float32))).squeeze(1).argmax())

    return NeuralAgent(np.zeros(len(HAND_FEATURES)), None, scorer="preview",
                       full_actions=config.get("full_actions", False), lookahead=config.get("lookahead", 0))


def make_chooser(spec: str):
    name, _, path = spec.partition("=")
    if name == "random":
        return demo.random_chooser(0)
    if name == "smart":
        return smart_chooser()
    if name.startswith("ppo"):
        from sb3_contrib import MaskablePPO
        return demo.model_chooser(MaskablePPO.load(path, device="cpu"), deterministic=True)
    if name.startswith("dqn"):
        import torch
        from eval_dqn import load
        q, keys, _ = load(Path(path))

        def choose(envs, obs, masks):
            n = obs["global"].shape[0]
            x = np.concatenate([obs[k].reshape(n, -1) for k in keys], axis=1).astype(np.float32)
            x = np.sign(x) * np.log1p(np.abs(x))
            with torch.no_grad():
                qv = q(torch.from_numpy(x)).numpy()
            qv[~masks] = -np.inf
            return [int(a) for a in qv.argmax(axis=1)]
        return choose
    if name.startswith("neuralq"):
        return load_neural_agent(*path.partition(":")[::2]).chooser()
    if name.startswith("simshop"):
        # hand from a trained approx-Q run, joker buying by simulated gain: simshop=<run>[:<threshold>[:<samples>]]
        # simshop=<run>[:<buy threshold>[:<samples>[:<replace threshold>]]]
        parts = path.split(":")
        run, thr, samples = parts[0], (parts[1:2] or ["0.1"])[0], (parts[2:3] or ["6"])[0]
        replace = parts[3] if len(parts) > 3 and parts[3] else None
        hand_samples = int(parts[4]) if len(parts) > 4 and parts[4] else None   # override the hand lookahead samples
        packs = len(parts) > 5 and parts[5] == "packs"
        from joker_sim import RoundModel
        # a neural Q run (runs/neuralq/...) supplies the hand policy through the network
        agent = load_neural_agent(run) if "neuralq" in run else load_agent(Path(run), "best")
        agent.sim = agent.sim or RoundModel(int(samples))
        agent.sim_greedy = float(thr)
        agent.sim_replace = float(replace) if replace else None
        agent.sim_packs = packs
        if hand_samples:
            from lookahead import Lookahead
            agent.lookahead = Lookahead(hand_samples, np.random.default_rng(12345))
        return agent.chooser()
    if name.startswith("approxq"):
        run, _, which = path.partition(":")
        return load_agent(Path(run), which or "best").chooser()
    raise SystemExit(f"unknown agent {spec!r}")


def play(choose, seed: int) -> dict:
    env = demo.make_env(reward=REWARD)
    obs, _ = env.reset(seed=seed)
    s = Counter()
    bought = Counter()
    prev_phase, done, info = None, False, {}
    while not done:
        g = env.game
        in_shop = g.phase == GamePhase.SHOP
        # a pack opened in the shop returns to the same shop: not a new visit
        if in_shop and prev_phase not in (GamePhase.SHOP, GamePhase.PACK_OPENING):
            s["shop_visits"] += 1
        prev_phase = g.phase
        before_jokers = Counter(j.key for j in g.jokers)
        before_dollars = g.dollars
        batch = {k: v[None] for k, v in obs.items()}
        action = choose([env], batch, env.action_masks()[None])[0]
        t = action.action_type if hasattr(action, "action_type") else env._action_table[int(action)].action_type
        if t in TYPE and in_shop:
            s[TYPE[t]] += 1
        obs, _, term, trunc, info = step(env, action)
        done = term or trunc
        g = env.game
        if in_shop or g.phase in (GamePhase.SHOP,):
            s["money_spent"] += max(0, before_dollars - g.dollars) if in_shop else 0
        gained = Counter(j.key for j in g.jokers) - before_jokers
        if gained and t != 9:
            s["jokers_bought"] += sum(gained.values())
            bought.update(gained)
    s["jokers_at_end"] = len(env.game.jokers)
    s["blinds_beaten"] = info.get("balatro/rounds_beaten", 0)
    s["ante_reached"] = info.get("balatro/ante_reached", 1)
    return {"stats": dict(s), "bought": dict(bought)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", action="append", required=True, help="random | smart | ppo=<zip> | dqn=<pt> | approxq=<run dir>[:final]")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--out", default=None)
    p.add_argument("--seed-base", type=int, default=None,
                   help="first game seed (default: the test seeds, 10_000_000); 30_000_000 = final holdout set")
    args = p.parse_args()

    keys = ["blinds_beaten", "ante_reached", "shop_visits", "jokers_bought", "money_spent", "rerolls",
            "jokers_sold", "packs_opened", "vouchers", "jokers_at_end"]
    base = demo.EVAL_SEED_BASE if args.seed_base is None else args.seed_base
    seeds = [base + k for k in range(args.episodes)]
    report = {}
    print(f"{'agent':10s} " + " ".join(f"{k[:12]:>12s}" for k in keys))
    for spec in args.agent:
        choose = make_chooser(spec)
        runs = [play(choose, s) for s in seeds]
        table = {k: np.array([r["stats"].get(k, 0) for r in runs], float) for k in keys}
        bought = sum((Counter(r["bought"]) for r in runs), Counter())
        label = spec.split("=")[0]
        report[label] = {"spec": spec, "episodes": len(runs),
                         **{k: {"mean": float(v.mean()), "std": float(v.std(ddof=1))} for k, v in table.items()},
                         "top_jokers": bought.most_common(10),
                         "per_seed_blinds": [int(r["stats"].get("blinds_beaten", 0)) for r in runs]}
        print(f"{label:10s} " + " ".join(f"{table[k].mean():12.2f}" for k in keys), flush=True)
    for label, r in report.items():
        print(f"{label}: top jokers {r['top_jokers'][:5]}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
