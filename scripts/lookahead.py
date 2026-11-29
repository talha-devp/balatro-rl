"""Monte Carlo lookahead for discards: sampled draws from the known remaining deck.

A discard throws k cards and draws k from the draw pile. The player knows which cards are left in
the pile (Balatro shows the deck), not their order, so we sample k of them uniformly without
replacement. For each sample we score the best play of the new hand with a fast evaluator and
average over samples (an expectimax chance node, estimated by sampling):

    p_beat(d)   = P[ best play after discard d reaches the chips still needed ]
    cover(d)    = E[ min(best score after d / chips needed, 2) ]

All candidates share the same M sampled orderings of the pile (common random numbers): a discard
of k cards draws the first k cards of each ordering, so candidates are compared on equal luck.

The evaluator: hand type from ranks/suits (straights, flushes, groups), base chips and mult from the
current hand levels, the scoring cards' chips (rank + bonuses, 0 when debuffed by the boss), and the
jokers' printed +mult / xmult / +chips. Conditional joker effects, enhancements and seals are ignored.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from jackdaw.cli.smart_agent import _chip_bonus

RANK_VALUE = {r: i for i, r in enumerate(["2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace"], 2)}


def card_tuple(card):
    """(rank value or 0, suit or '', chips) — what the evaluator needs from a CardView."""
    return RANK_VALUE.get(card.rank, 0), card.suit or "", _chip_bonus(card)


def joker_totals(jokers):
    from approxq_agent import joker_numbers
    flat_mult = flat_chips = 0.0
    x_mult = 1.0
    for j in jokers:
        if getattr(j, "debuff", False):
            continue
        m, x, c, _ = joker_numbers(j)
        flat_mult, x_mult, flat_chips = flat_mult + m, x_mult * x, flat_chips + c
    return flat_mult, x_mult, flat_chips


def best_score(cards, levels, jt) -> float:
    """Best score among the plays of up to 5 of these cards. cards: list of card_tuple."""
    flat_mult, x_mult, flat_chips = jt
    by_rank: dict[int, list[float]] = {}
    by_suit: dict[str, list[tuple[int, float]]] = {}
    for v, s, c in cards:
        if v:
            by_rank.setdefault(v, []).append(c)
        if s:
            by_suit.setdefault(s, []).append((v, c))

    def score(hand_type, chips):
        lv = levels.get(hand_type)
        base_c, base_m = (lv.chips, lv.mult) if lv is not None else (5, 1)
        return (base_c + chips + flat_chips) * (base_m + flat_mult) * x_mult

    best = score("High Card", max((c for _, _, c in cards), default=0))
    groups = sorted(((len(cs), v, sorted(cs, reverse=True)) for v, cs in by_rank.items()), reverse=True)
    pairs = [g for g in groups if g[0] >= 2]
    if pairs:
        best = max(best, score("Pair", sum(max(pairs, key=lambda g: sum(g[2][:2]))[2][:2])))
    if len(pairs) >= 2:
        top2 = sorted((sum(g[2][:2]) for g in pairs), reverse=True)[:2]
        best = max(best, score("Two Pair", sum(top2)))
    trips = [g for g in groups if g[0] >= 3]
    if trips:
        t = max(trips, key=lambda g: sum(g[2][:3]))
        best = max(best, score("Three of a Kind", sum(t[2][:3])))
        others = [g for g in pairs if g[1] != t[1]]
        if others:
            p = max(others, key=lambda g: sum(g[2][:2]))
            best = max(best, score("Full House", sum(t[2][:3]) + sum(p[2][:2])))
    quads = [g for g in groups if g[0] >= 4]
    if quads:
        best = max(best, score("Four of a Kind", max(sum(g[2][:4]) for g in quads)))

    def straight_chips(values_chips):
        """Best chips of a 5-card straight among (value, chips) pairs, or None."""
        top: dict[int, float] = {}
        for v, c in values_chips:
            if v and c >= top.get(v, -1):
                top[v] = c
        if 14 in top:
            top[1] = top[14]
        found = None
        for low in range(1, 11):
            run = [low + i for i in range(5)]
            if all(r in top for r in run):
                found = max(found or 0, sum(top[r] for r in run))
        return found

    s = straight_chips([(v, c) for v, _, c in cards])
    if s is not None:
        best = max(best, score("Straight", s))
    for suit_cards in by_suit.values():
        if len(suit_cards) >= 5:
            best = max(best, score("Flush", sum(sorted((c for _, c in suit_cards), reverse=True)[:5])))
            sf = straight_chips(suit_cards)
            if sf is not None:
                best = max(best, score("Straight Flush", sf))
    return best


class Lookahead:
    """Per decision: shared sampled pile orderings, then p_beat / cover for each discard."""

    def __init__(self, samples: int = 8, rng=None):
        self.samples = samples
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def prepare(self, game):
        self.hand = [card_tuple(c) for c in game.hand]
        pile = [card_tuple(c) for c in game.deck]
        self.levels = game.hand_levels
        self.jt = joker_totals(game.jokers)
        blind = game.blind
        self.need = max(1.0, (blind.chips if blind else 1.0) - game.chips)
        self.orders = [[pile[i] for i in self.rng.permutation(len(pile))] for _ in range(self.samples)] if pile else []
        self.now = best_score(self.hand, self.levels, self.jt)

    def discard(self, cards) -> tuple[float, float]:
        """(p_beat, cover) after discarding these hand positions."""
        if not self.orders:
            v = self.now
            return float(v >= self.need), min(v / self.need, 2.0)
        thrown = set(cards)
        kept = [c for i, c in enumerate(self.hand) if i not in thrown]
        k = len(thrown)
        scores = [best_score(kept + order[:k], self.levels, self.jt) for order in self.orders]
        return float(np.mean([s >= self.need for s in scores])), float(np.mean([min(s / self.need, 2.0) for s in scores]))
