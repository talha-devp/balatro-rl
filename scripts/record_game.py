"""Record one game of an agent step by step, for the replay viewer (website/replay.html).

    uv run python scripts/record_game.py --agent approxq=runs/approxq/s2-full-la6 --seed 10000007 \
        --out website/replays/approxq-10000007.json

The agent spec is the one shop_stats.py takes (random | smart | ppo=<zip> | dqn=<pt> | approxq=<run>[:final]).
Each step stores what the player sees before acting (phase, ante, blind and its target, chips scored,
hands/discards left, money, the hand, jokers, shop offers, raised hand levels), the action taken in
words, and for a played hand the engine's score.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shop_stats import REWARD, make_chooser  # noqa: E402
from approxq_agent import step  # noqa: E402

import balatro_sb3 as demo  # noqa: E402
from jackdaw.engine.actions import GamePhase  # noqa: E402
from jackdaw.engine.data import load  # noqa: E402
from jackdaw.env import ActionType  # noqa: E402

CENTERS = load("centers")
BLINDS = load("blinds")


def name(key: str) -> str:
    return (CENTERS.get(key) or BLINDS.get(key) or {}).get("name") or key


def card(c) -> dict:
    return {"r": c.rank, "s": c.suit, "enh": None if c.key == "c_base" else name(c.key),
            "ed": c.edition, "seal": c.seal, "debuff": bool(c.debuff), "down": bool(c.face_down)}


def describe(game, fa) -> dict:
    t = ActionType(fa.action_type)
    out = {"type": t.name, "cards": list(fa.card_target or ())}
    e = fa.entity_target
    try:
        if t == ActionType.BuyCard:
            out["item"] = name(game.shop_jokers[e].key)
        elif t == ActionType.OpenBooster:
            out["item"] = name(game.shop_boosters[e].key)
        elif t == ActionType.RedeemVoucher:
            out["item"] = name(game.shop_vouchers[e].key)
        elif t == ActionType.SellJoker:
            out["item"] = name(game.jokers[e].key)
        elif t in (ActionType.UseConsumable, ActionType.SellConsumable):
            out["item"] = name(game.consumables[e].key)
        elif t == ActionType.PickPackCard:
            out["item"] = name(game.pack_cards[e].key)
    except (IndexError, TypeError):
        pass
    return out


def snapshot(game) -> dict:
    b = game.blind
    s = {"phase": game.phase.value, "ante": game.ante, "round": game.round, "dollars": game.dollars,
         "chips": float(game.chips), "hands_left": game.hands_left, "discards_left": game.discards_left,
         "blind": {"name": name(b.key), "chips": float(b.chips), "boss": bool(b.boss)} if b else None,
         "hand": [card(c) for c in game.hand],
         "jokers": [{"name": name(j.key), "ed": j.edition} for j in game.jokers],
         "consumables": [name(c.key) for c in game.consumables],
         "levels": {k: v.level for k, v in game.hand_levels.items() if v.level > 1}}
    if game.phase == GamePhase.SHOP:
        s["shop"] = [{"name": name(c.key), "cost": c.cost} for c in game.shop_jokers] + \
                    [{"name": name(c.key), "cost": c.cost} for c in game.shop_boosters] + \
                    [{"name": name(c.key), "cost": c.cost} for c in game.shop_vouchers]
    if game.phase == GamePhase.PACK_OPENING:
        s["pack"] = [name(c.key) if c.rank is None else f"{c.rank} of {c.suit}" for c in game.pack_cards]
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", required=True)
    p.add_argument("--label", default=None, help="name shown in the viewer")
    p.add_argument("--seed", type=int, default=demo.EVAL_SEED_BASE)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    choose = make_chooser(a.agent)
    env = demo.make_env(reward=REWARD)
    obs, _ = env.reset(seed=a.seed)
    steps, done, info = [], False, {}
    while not done:
        game = env.game
        rec = snapshot(game)
        batch = {k: v[None] for k, v in obs.items()}
        action = choose([env], batch, env.action_masks()[None])[0]
        fa = action if hasattr(action, "action_type") else env._action_table[int(action)]
        rec["action"] = describe(game, fa)
        obs, _, term, trunc, info = step(env, action)
        done = term or trunc
        if fa.action_type == ActionType.PlayHand and env.game.last_score is not None:
            sc = env.game.last_score
            rec["score"] = {"hand_type": sc.hand_type, "chips": float(sc.chips), "mult": float(sc.mult),
                            "total": float(sc.total)}
        steps.append(rec)
    result = {"agent": a.label or a.agent.split("=")[0], "spec": a.agent, "seed": a.seed,
              "blinds_beaten": int(info.get("balatro/rounds_beaten", 0)),
              "ante_reached": int(info.get("balatro/ante_reached", 1)), "won": bool(info.get("balatro/won", False)),
              "steps": steps}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{result['agent']} seed {a.seed}: {result['blinds_beaten']} blinds, ante {result['ante_reached']}, "
          f"{len(steps)} steps -> {a.out}")


if __name__ == "__main__":
    main()
