"""Linear (approximate) Q-learning agent for Balatro: features, build-power potential, hybrid policy.

Two learners, each a linear Q-function Q_w(s, a) = w . f(s, a) over its own feature set:

- hand learner: PlayHand / Discard (which cards);
- shop learner (optional): buy a joker, sell a joker, reroll, or leave the shop.

Everything else (blind selection, vouchers, booster packs, consumables, cash-out, and the shop when
the shop learner is off) is decided by Jackdaw's hand-written smart agent.

phi(game) is an estimate of the build's scoring power, used both as a shop feature (how much a
joker would add) and for potential-based reward shaping (Ng, Harada & Russell 1999):
F(s, s') = gamma * Phi(s') - Phi(s), with Phi = lambda * phi and Phi(terminal) = 0.
"""

from __future__ import annotations

import itertools
import math
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "jackdaw_examples"))
import balatro_sb3 as demo  # noqa: E402
from evaluate_agents import smart_chooser  # noqa: E402

from jackdaw.cli.smart_agent import _HAND_PRIORITY, _card_set, _estimate_hand_score  # noqa: E402
from jackdaw.engine.actions import GamePhase  # noqa: E402
from jackdaw.env import FactoredAction  # noqa: E402
from jackdaw.env.game_interface import game_state  # noqa: E402

PLAY, DISCARD, REROLL, NEXT_ROUND, BUY, SELL_JOKER = 0, 1, 5, 6, 8, 9
REDEEM_VOUCHER, OPEN_BOOSTER, PICK_PACK_CARD = 12, 13, 14
#: Vouchers the Balatro wiki recommends early (more hands/discards, shop size, prices, planets).
GOOD_VOUCHERS = {"v_grabber", "v_nacho_tong", "v_wasteful", "v_recyclomancy", "v_overstock_norm",
                 "v_clearance_sale", "v_telescope", "v_planet_merchant", "v_reroll_surplus"}
RANK_ORDER = {r: i for i, r in enumerate(["2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace"])}

HAND_FEATURES = [
    "play.bias",            # 1 for a play
    "play.cover",           # min(estimated score / chips still needed, 2)
    "play.beats_blind",     # 1 if the estimated score reaches the chips still needed
    "play.hand_strength",   # hand type, 0 (High Card) .. 1 (Flush Five)
    "play.n_cards",         # cards played / 5
    "play.last_hand_short", # 1 if it is the last hand and it does not beat the blind
    "play.hands_left",      # hands left / 4, when the play does not end the round
    "disc.bias",            # 1 for a discard
    "disc.n_cards",         # cards discarded / 5
    "disc.best_cover",      # min(best play available now / chips needed, 2): what we give up
    "disc.breaks_best",     # share of the best play's cards that are thrown away
    "disc.flush_draw",      # most cards of one suit kept / 5
    "disc.straight_draw",   # longest run of consecutive ranks kept / 5
    "disc.rank_group",      # most cards of one rank kept / 4
    "disc.hands_left",      # hands left / 4
    "disc.discards_left",   # discards left / 4
    "disc.mc_p_beat",       # lookahead: P[best play after the discard reaches the chips needed]
    "disc.mc_cover",        # lookahead: E[min(best play after the discard / chips needed, 2)]
]

SHOP_FEATURES = [
    "buy.bias",             # 1 for buying a joker
    "buy.power_gain",       # phi(build with the joker) - phi(build now)
    "buy.flat_mult",        # the joker's printed +mult / 10
    "buy.x_mult",           # the joker's printed xmult - 1
    "buy.chips",            # the joker's printed +chips / 50
    "buy.conditional",      # 1 if the joker's effect has no printed number (conditional/special)
    "buy.edition",          # 1 for foil / holo / polychrome / negative
    "buy.cost",             # price / 10
    "buy.money_left",       # dollars after buying / 20
    "buy.interest_loss",    # interest tiers ($5 steps, max 5) lost by buying / 5
    "buy.n_jokers",         # jokers owned / 5
    "reroll.bias",          # 1 for a reroll
    "reroll.cost",          # reroll price / 10
    "reroll.money",         # dollars / 20
    "reroll.n_jokers",      # jokers owned / 5
    "leave.bias",           # 1 for leaving the shop
    "leave.interest",       # interest tiers kept / 5
    "leave.n_jokers",       # jokers owned / 5
    "leave.ante",           # ante / 8
    "sell.bias",            # 1 for selling a joker
    "sell.power_loss",      # phi(build now) - phi(build without the joker)
    "sell.slots_full",      # 1 if every joker slot is taken
    # --- extended shop (shop_scope="full"): planets, booster packs, vouchers
    "planet.bias",          # 1 for buying a planet card
    "planet.focus",         # 1 if it levels the focus hand type (most played so far)
    "planet.gain",          # relative base-score gain of that hand type from one level
    "planet.cost",          # price / 10
    "planet.money_left",    # dollars after buying / 20
    "pack.bias",            # 1 for opening a booster pack
    "pack.celestial",       # pack kind one-hot: Celestial (planets)
    "pack.buffoon",         # Buffoon (jokers)
    "pack.arcana",          # Arcana (tarots)
    "pack.other",           # Standard / Spectral
    "pack.cost",            # price / 10
    "pack.money_left",      # dollars after buying / 20
    "voucher.bias",         # 1 for redeeming a voucher
    "voucher.recommended",  # 1 if in GOOD_VOUCHERS
    "voucher.cost",         # price / 10
    "voucher.money_left",   # dollars after buying / 20
    # --- simulation-based joker value (joker_sim.py), 0 when off
    "buy.sim_gain",         # log(mean best score of sampled hands with the joker / without)
]
HF = {n: i for i, n in enumerate(HAND_FEATURES)}

from jackdaw.engine.data import load as _load_data  # noqa: E402
_CENTERS = _load_data("centers")
PLANET_HAND = {k: v.get("config", {}).get("hand_type") for k, v in _CENTERS.items() if v.get("set") == "Planet"}
BOOSTER_KIND = {k: v.get("kind") for k, v in _CENTERS.items() if v.get("set") == "Booster"}
HANDS = _load_data("hands")
SF = {n: i for i, n in enumerate(SHOP_FEATURES)}


def _num(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------- rewards
def blinds_reward(t) -> float:
    """+1 for every blind beaten, nothing else: the reward is the metric we report."""
    return 1.0 if t.blind_beaten else 0.0


def make_reward(spec: str):
    """"blinds" (above), or one of Jackdaw's built-ins via the demo helper ("sparse", "shaped:...")."""
    return blinds_reward if spec == "blinds" else demo.make_reward(spec)


# --------------------------------------------------------------------------- scoring
def play_score(game, cards, scorer: str) -> tuple[str, float]:
    """(hand type, score) of playing these hand positions now.

    "preview": the engine scores the play on a copy (jokers, enhancements, editions, seals, boss
    debuffs), with every chance roll at its least lucky value so no future RNG is used.
    "estimate": the smart agent's rough estimate (chips of all selected cards, printed joker values).
    """
    if scorer == "preview":
        try:
            s = game.preview_play(tuple(cards), rolls="low")
        except Exception:  # a selection the rules refuse (e.g. The Psychic wants 5 cards)
            return "High Card", 0.0
        return s.hand_type, float(s.total)
    return _estimate_hand_score(game, cards, game.hand, game.jokers, game.hand_levels)


# --------------------------------------------------------------------------- build power
REFERENCE_HANDS = (("Pair", 2, 20), ("Two Pair", 4, 30), ("Three of a Kind", 3, 30), ("Straight", 5, 40), ("Flush", 5, 40))


def joker_numbers(card) -> tuple[float, float, float, bool]:
    """(+mult, xmult, +chips, conditional) from the joker's printed ability values."""
    a = card.ability
    mult = _num(a.get("t_mult")) + _num(a.get("mult"))
    x = max(1.0, _num(a.get("x_mult"), 1.0))
    chips = _num(a.get("t_chips"))
    extra = a.get("extra")
    if isinstance(extra, (int, float)) and not mult and x == 1 and not chips:
        mult = 0.0  # 'extra' means different things per joker: treat as conditional
    conditional = mult == 0 and x == 1 and chips == 0
    return mult, x, chips, conditional


def phi(levels: Mapping, jokers) -> float:
    """log of the mean estimated score of a few reference hands, given hand levels and jokers.
    Rough on purpose: printed +mult/xmult/+chips and editions only, conditions ignored."""
    flat_mult = flat_chips = 0.0
    x_mult = 1.0
    for j in jokers:
        if getattr(j, "debuff", False):
            continue
        m, x, c, _ = joker_numbers(j)
        flat_mult, x_mult, flat_chips = flat_mult + m, x_mult * x, flat_chips + c
        if j.edition == "foil":
            flat_chips += 50
        elif j.edition == "holo":
            flat_mult += 10
        elif j.edition == "polychrome":
            x_mult *= 1.5
    scores = []
    for name, _, card_chips in REFERENCE_HANDS:
        level = levels.get(name)
        base_c, base_m = (level.chips, level.mult) if level is not None else (10, 2)
        scores.append((base_c + card_chips + flat_chips) * (base_m + flat_mult) * x_mult)
    return math.log(sum(scores) / len(scores))


# --------------------------------------------------------------------------- hand features
def kept_shape(hand, kept):
    suits = Counter(hand[i].suit for i in kept if hand[i].suit)
    ranks = sorted({RANK_ORDER[hand[i].rank] for i in kept if hand[i].rank in RANK_ORDER})
    groups = Counter(hand[i].rank for i in kept if hand[i].rank)
    run = best = 0
    prev = None
    for r in ranks:
        run = run + 1 if prev is not None and r == prev + 1 else 1
        best, prev = max(best, run), r
    return max(suits.values(), default=0) / 5, best / 5, max(groups.values(), default=0) / 4


def hand_features(game, actions, scorer="preview", lookahead=None):
    """Feature matrix (len(actions), len(HAND_FEATURES)) for PlayHand / Discard FactoredActions."""
    hand = game.hand
    blind = game.blind
    need = max(1.0, (blind.chips if blind else 1.0) - game.chips)
    hands, discards = game.hands_left, game.discards_left
    X = np.zeros((len(actions), len(HAND_FEATURES)), np.float32)
    plays = {}
    for row, fa in enumerate(actions):
        if fa.action_type != PLAY:
            continue
        cards = list(fa.card_target or ())
        htype, est = play_score(game, cards, scorer)
        plays[row] = (cards, est)
        beats = est >= need
        X[row, HF["play.bias"]] = 1
        X[row, HF["play.cover"]] = min(est / need, 2.0)
        X[row, HF["play.beats_blind"]] = float(beats)
        X[row, HF["play.hand_strength"]] = 1 - _HAND_PRIORITY.index(htype) / 11 if htype in _HAND_PRIORITY else 0
        X[row, HF["play.n_cards"]] = len(cards) / 5
        X[row, HF["play.last_hand_short"]] = float(hands == 1 and not beats)
        X[row, HF["play.hands_left"]] = 0 if beats else (hands - 1) / 4
    best_cards, best_est = max(plays.values(), key=lambda p: p[1]) if plays else ([], 0.0)
    if lookahead is not None and any(fa.action_type == DISCARD for fa in actions):
        lookahead.prepare(game)
    for row, fa in enumerate(actions):
        if fa.action_type != DISCARD:
            continue
        cards = set(fa.card_target or ())
        kept = [k for k in range(len(hand)) if k not in cards]
        flush, straight, group = kept_shape(hand, kept)
        X[row, HF["disc.bias"]] = 1
        X[row, HF["disc.n_cards"]] = len(cards) / 5
        X[row, HF["disc.best_cover"]] = min(best_est / need, 2.0)
        X[row, HF["disc.breaks_best"]] = len(cards & set(best_cards)) / max(1, len(best_cards))
        X[row, HF["disc.flush_draw"]] = flush
        X[row, HF["disc.straight_draw"]] = straight
        X[row, HF["disc.rank_group"]] = group
        X[row, HF["disc.hands_left"]] = hands / 4
        X[row, HF["disc.discards_left"]] = discards / 4
        if lookahead is not None:
            X[row, HF["disc.mc_p_beat"]], X[row, HF["disc.mc_cover"]] = lookahead.discard(cards)
    return X


def all_card_actions(env):
    """Every PlayHand / Discard of 1-5 hand cards the env allows now, not only the table's sample
    (the table keeps at most 200 selections of a kind, so it can miss the best play)."""
    n = len(env.game.hand)
    out = []
    for t in (PLAY, DISCARD):
        for k in range(1, min(5, n) + 1):
            for combo in itertools.combinations(range(n), k):
                fa = FactoredAction(t, combo, None)
                if env.offers(fa):
                    out.append(fa)
    return out


def step(env, action):
    """Step with a table index or a FactoredAction (one the table may not hold)."""
    if isinstance(action, FactoredAction):
        return env.step_factored(action)
    return env.step(int(action))


# --------------------------------------------------------------------------- shop features
def card_set_at(game, fa) -> str:
    shop = game.shop_jokers
    if fa.action_type != BUY or fa.entity_target is None or fa.entity_target >= len(shop):
        return ""
    return _card_set(shop[fa.entity_target])


def focus_hand(levels) -> str | None:
    """The most played hand type so far (ties: higher level); None before any play."""
    best = max(levels.items(), key=lambda kv: (kv[1].played, kv[1].level), default=None)
    return best[0] if best and best[1].played > 0 else None


def shop_learner_owns(game, fa, scope: str) -> bool:
    t = fa.action_type
    if t in (REROLL, NEXT_ROUND, SELL_JOKER):
        return True
    if scope == "full" and t in (REDEEM_VOUCHER, OPEN_BOOSTER):
        return True
    kind = card_set_at(game, fa)
    return kind == "Joker" or (scope == "full" and kind == "Planet")


def is_joker_buy(game, fa) -> bool:
    shop = game.shop_jokers
    return fa.action_type == BUY and fa.entity_target is not None and fa.entity_target < len(shop) \
        and _card_set(shop[fa.entity_target]) == "Joker"


def shop_features(game, actions, sim=None):
    dollars, jokers, levels = game.dollars, list(game.jokers), game.hand_levels
    shop = game.shop_jokers
    slots = game_state(game).joker_slots
    reroll_cost = game.to_dict()["current_round"]["reroll_cost"]
    base = phi(levels, jokers)
    nj = len(jokers) / 5
    tiers = min(max(dollars, 0), 25) // 5
    X = np.zeros((len(actions), len(SHOP_FEATURES)), np.float32)
    focus = focus_hand(levels)
    sim_gain = {}
    if sim is not None:
        keys = {shop[fa.entity_target].key for fa in actions
                if fa.action_type == BUY and card_set_at(game, fa) == "Joker"}
        sim_gain = sim.gains(game, sorted(keys)) if keys else {}
    for row, fa in enumerate(actions):
        t = fa.action_type
        if t == BUY and card_set_at(game, fa) == "Planet":
            card = shop[fa.entity_target]
            hand_type = PLANET_HAND.get(card.key)
            lv, hd = levels.get(hand_type), HANDS.get(hand_type, {})
            if lv is not None and hd:
                gain = (lv.chips + hd['l_chips']) * (lv.mult + hd['l_mult']) / max(1.0, lv.chips * lv.mult) - 1
            else:
                gain = 0.0
            X[row, SF["planet.bias"]] = 1
            X[row, SF["planet.focus"]] = float(hand_type is not None and hand_type == focus)
            X[row, SF["planet.gain"]] = gain
            X[row, SF["planet.cost"]] = card.cost / 10
            X[row, SF["planet.money_left"]] = (dollars - card.cost) / 20
        elif t == OPEN_BOOSTER:
            card = game.shop_boosters[fa.entity_target]
            kind = BOOSTER_KIND.get(card.key, "")
            X[row, SF["pack.bias"]] = 1
            X[row, SF["pack.celestial"]] = float(kind == "Celestial")
            X[row, SF["pack.buffoon"]] = float(kind == "Buffoon")
            X[row, SF["pack.arcana"]] = float(kind == "Arcana")
            X[row, SF["pack.other"]] = float(kind not in ("Celestial", "Buffoon", "Arcana"))
            X[row, SF["pack.cost"]] = card.cost / 10
            X[row, SF["pack.money_left"]] = (dollars - card.cost) / 20
        elif t == REDEEM_VOUCHER:
            card = game.shop_vouchers[fa.entity_target]
            X[row, SF["voucher.bias"]] = 1
            X[row, SF["voucher.recommended"]] = float(card.key in GOOD_VOUCHERS)
            X[row, SF["voucher.cost"]] = card.cost / 10
            X[row, SF["voucher.money_left"]] = (dollars - card.cost) / 20
        elif t == BUY:
            card = shop[fa.entity_target]
            m, x, c, cond = joker_numbers(card)
            left = dollars - card.cost
            X[row, SF["buy.bias"]] = 1
            X[row, SF["buy.power_gain"]] = phi(levels, jokers + [card]) - base
            X[row, SF["buy.flat_mult"]] = m / 10
            X[row, SF["buy.x_mult"]] = x - 1
            X[row, SF["buy.chips"]] = c / 50
            X[row, SF["buy.conditional"]] = float(cond)
            X[row, SF["buy.edition"]] = float(bool(card.edition))
            X[row, SF["buy.cost"]] = card.cost / 10
            X[row, SF["buy.money_left"]] = left / 20
            X[row, SF["buy.interest_loss"]] = (tiers - min(max(left, 0), 25) // 5) / 5
            X[row, SF["buy.n_jokers"]] = nj
            X[row, SF["buy.sim_gain"]] = sim_gain.get(card.key, 0.0)
        elif t == REROLL:
            X[row, SF["reroll.bias"]] = 1
            X[row, SF["reroll.cost"]] = reroll_cost / 10
            X[row, SF["reroll.money"]] = dollars / 20
            X[row, SF["reroll.n_jokers"]] = nj
        elif t == NEXT_ROUND:
            X[row, SF["leave.bias"]] = 1
            X[row, SF["leave.interest"]] = tiers / 5
            X[row, SF["leave.n_jokers"]] = nj
            X[row, SF["leave.ante"]] = game.ante / 8
        elif t == SELL_JOKER:
            rest = [j for k, j in enumerate(jokers) if k != fa.entity_target]
            X[row, SF["sell.bias"]] = 1
            X[row, SF["sell.power_loss"]] = base - phi(levels, rest)
            X[row, SF["sell.slots_full"]] = float(len(jokers) >= slots)
    return X


# --------------------------------------------------------------------------- policy
class HybridAgent:
    """Smart agent everywhere, except the decisions the linear learners own."""

    def __init__(self, w_hand, w_shop=None, rng=None, scorer="preview", full_actions=False, lookahead=0,
                 shop_scope="jokers", sim_jokers=0):
        self.w = {"hand": w_hand, "shop": w_shop}
        from joker_sim import RoundModel
        self.sim = RoundModel(sim_jokers) if sim_jokers else None
        self.shop_scope = shop_scope
        self.scorer, self.full_actions = scorer, full_actions
        from lookahead import Lookahead
        self.lookahead = Lookahead(lookahead, np.random.default_rng(12345)) if lookahead else None
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.smart = smart_chooser()
        self.sim_greedy = None   # threshold on sim_gain; see sim_greedy_shop
        self.sim_replace = None  # threshold on the gain of selling an owned joker for a shop joker
        self.sim_packs = False   # also pick pack cards with the model (sim_pack_pick)

    def sim_pack_pick(self, env, smart_action):
        """In a booster pack: take the joker with the largest simulated gain (Buffoon packs) or the
        planet of the most played hand type (Celestial packs). None keeps the smart agent's pick."""
        game, table = env.game, env._action_table
        picks = [i for i in np.flatnonzero(env.action_masks()) if table[i].action_type == PICK_PACK_CARD]
        if not picks:
            return None
        cards = game.pack_cards
        jokers = [i for i in picks if table[i].entity_target < len(cards)
                  and _card_set(cards[table[i].entity_target]) == "Joker"]
        if jokers and len(game.jokers) < game_state(game).joker_slots:
            gains = self.sim.gains(game, sorted({cards[table[i].entity_target].key for i in jokers}))
            best = max(jokers, key=lambda i: gains.get(cards[table[i].entity_target].key, 0.0))
            if gains.get(cards[table[best].entity_target].key, 0.0) > self.sim_greedy:
                return int(best)
        focus = focus_hand(game.hand_levels)
        planets = [i for i in picks if table[i].entity_target < len(cards)
                   and PLANET_HAND.get(cards[table[i].entity_target].key) == focus]
        if focus and planets:
            return int(planets[0])
        return None

    def sim_greedy_shop(self, env, smart_action):
        """Model-based joker buying (one-step lookahead with the simulator as the model).

        Whenever the smart agent would buy a joker, leave or reroll, buy instead the affordable joker
        with the largest simulated gain if that gain exceeds the threshold and a slot is free;
        a joker the smart agent wants but whose gain is below the threshold is not bought (the
        action becomes the smart agent's choice with that joker removed: leaving the shop).
        Returns a table index, or None to keep the smart agent's choice."""
        game, table = env.game, env._action_table
        fa = table[smart_action]
        mask = env.action_masks()
        visit = (game.ante, game.round)
        if getattr(self, "_visit", None) != visit:
            self._visit, self._bought_here, self._pending_buy = visit, set(), None
        if self._pending_buy is not None:  # just sold a joker to make room: buy the planned one
            target, self._pending_buy = self._pending_buy, None
            for i in np.flatnonzero(mask):
                if is_joker_buy(game, table[i]) and game.shop_jokers[table[i].entity_target].key == target:
                    self._bought_here.add(target)
                    return int(i)
        if not (fa.action_type in (REROLL, NEXT_ROUND) or is_joker_buy(game, fa)):
            return None
        buys = [i for i in np.flatnonzero(mask) if is_joker_buy(game, table[i])]
        if len(game.jokers) >= game_state(game).joker_slots:
            # slots full (the env then offers no joker buys): sell the owned joker whose replacement
            # by a shop joker gains the most; the buy becomes legal on the next step
            if self.sim_replace is None:
                return None
            offers = {c.key: c.cost for c in game.shop_jokers if _card_set(c) == "Joker"}
            if not offers:
                return None
            options = []
            for gain, k, c in self.sim.replacements(game, sorted(offers)):
                if gain > self.sim_replace and game.jokers[k].key not in self._bought_here \
                        and game.dollars + game.jokers[k].sell_cost >= offers[c]:
                    options.append((gain, k, c))
            if not options:
                return None
            _, k, c = max(options)
            sells = [i for i in np.flatnonzero(mask)
                     if table[i].action_type == SELL_JOKER and table[i].entity_target == k]
            if not sells:
                return None
            self._pending_buy = c
            return int(sells[0])
        if not buys:
            return None
        keys = {game.shop_jokers[table[i].entity_target].key for i in buys}
        gains = self.sim.gains(game, sorted(keys))
        best = max(buys, key=lambda i: gains.get(game.shop_jokers[table[i].entity_target].key, 0.0))
        best_gain = gains.get(game.shop_jokers[table[best].entity_target].key, 0.0)
        if best_gain > self.sim_greedy:
            self._bought_here.add(game.shop_jokers[table[best].entity_target].key)
            return int(best)
        if is_joker_buy(game, fa):  # the smart agent's joker adds (almost) nothing: leave instead
            leave = [i for i in np.flatnonzero(mask) if table[i].action_type == NEXT_ROUND]
            return int(leave[0]) if leave else None
        return None

    def decision(self, env):
        """(smart_action, None) when the smart agent acts, else (None, (learner, legal_idx, X))."""
        smart_action = self.smart([env], None, None)[0]
        table = env._action_table
        game = env.game
        if self.sim is not None:
            self.sim.observe(game)
        t = table[smart_action].action_type
        if t in (PLAY, DISCARD):
            if self.full_actions:
                legal = all_card_actions(env)
                actions = legal
            else:
                legal = [i for i in np.flatnonzero(env.action_masks()) if table[i].action_type in (PLAY, DISCARD)]
                actions = [table[i] for i in legal]
            return None, ("hand", legal, hand_features(game, actions, self.scorer, self.lookahead))
        if self.sim_greedy is not None and game.phase == GamePhase.SHOP:
            choice = self.sim_greedy_shop(env, smart_action)
            if choice is not None:
                return choice, None
        if self.sim_greedy is not None and self.sim_packs and game.phase == GamePhase.PACK_OPENING \
                and table[smart_action].action_type == PICK_PACK_CARD:
            choice = self.sim_pack_pick(env, smart_action)
            if choice is not None:
                return choice, None
        if self.w["shop"] is not None and game.phase == GamePhase.SHOP and \
                shop_learner_owns(game, table[smart_action], self.shop_scope):
            legal = [i for i in np.flatnonzero(env.action_masks())
                     if shop_learner_owns(game, table[i], self.shop_scope)]
            if legal:
                return None, ("shop", legal, shop_features(game, [table[i] for i in legal], self.sim))
        return smart_action, None

    def pick(self, learner, X, eps, guide=None):
        """epsilon-greedy; with probability eps explore: the guide's row if given, else a random one."""
        if self.rng.random() < eps:
            return guide if guide is not None else int(self.rng.integers(len(X)))
        return int(np.argmax(X @ self.w[learner]))

    def guide_row(self, env, legal):
        """Row of the smart agent's choice among `legal` (indices or FactoredActions), or None."""
        sa = self.smart([env], None, None)[0]
        fa = env._action_table[sa]
        for row, a in enumerate(legal):
            if (a == sa) if not isinstance(a, FactoredAction) else (a == fa):
                return row
        return None

    def chooser(self):
        """Greedy policy in the form demo.run_episodes expects."""
        def choose(envs, obs, masks):
            out = []
            for env in envs:
                smart_action, dec = self.decision(env)
                if dec is None:
                    out.append(int(smart_action))
                else:
                    learner, legal, X = dec
                    out.append(legal[self.pick(learner, X, 0.0)])
            return out
        return choose

    def evaluate(self, seeds, max_steps=2_000) -> dict:
        """Greedy play from each seed (demo.run_episodes + summarize, stepping actions the
        table may not hold)."""
        choose = self.chooser()
        res = []
        for seed in seeds:
            env = demo.make_env(max_steps=max_steps)
            env.reset(seed=seed)
            done, total, length, info, trunc = False, 0.0, 0, {}, False
            while not done:
                _, r, term, trunc, info = step(env, choose([env], None, None)[0])
                total, length, done = total + r, length + 1, term or trunc
            res.append((info.get("balatro/ante_reached", 1), info.get("balatro/rounds_beaten", 0),
                        info.get("balatro/won", False), total, length, trunc))
        a = np.array(res, float)
        return {"episodes": float(len(res)), "ante_reached": a[:, 0].mean(), "blinds_beaten": a[:, 1].mean(),
                "win_rate": a[:, 2].mean(), "reward": a[:, 3].mean(), "length": a[:, 4].mean(),
                "truncated": a[:, 5].mean(), "refused": 0.0}


def load_agent(run_dir: Path, which: str = "best") -> HybridAgent:
    import json
    weights = json.loads((Path(run_dir) / f"weights_{which}.json").read_text())
    if "hand" not in weights:  # first runs saved the hand weights only, as a flat mapping
        weights = {"hand": weights, "shop": None}
    w_hand = np.array([weights["hand"].get(n, 0.0) for n in HAND_FEATURES])
    w_shop = np.array([weights["shop"].get(n, 0.0) for n in SHOP_FEATURES]) if weights.get("shop") else None
    config_path = Path(run_dir) / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    agent = HybridAgent(w_hand, w_shop, scorer=config.get("scorer", "estimate"),
                       full_actions=config.get("full_actions", False), lookahead=config.get("lookahead", 0),
                       shop_scope=config.get("shop_scope", "jokers"), sim_jokers=config.get("sim_jokers", 0))
    agent.sim_greedy, agent.sim_replace = config.get("sim_greedy"), config.get("sim_replace")
    return agent
