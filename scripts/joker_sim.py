"""Simulation-based joker value: what a joker adds to the scores of sampled hands.

The simulator is used as a model (model-based evaluation): at the start of each round we keep a
copy of the run (`RoundModel.observe`). To value a build, we take that copy, sell the jokers no
longer owned, add the jokers bought since then, turn the boss effect off, deal M sampled 8-card
hands from the full deck and score the best play of each with the engine (`preview_play`, chance
rolls at their least lucky value). The value of a build is the mean best score; a joker's gain is

    sim_gain(j) = log( value(build + j) / value(build) )

and a replacement (sell owned joker k, buy j) gains log(value(build - k + j) / value(build)).
All builds of one round are scored on the same sampled hands (common random numbers).
Conditional jokers (suit, rank, face cards, hand type ...) are valued correctly, which printed
numbers cannot do. Economy and slowly scaling jokers are undervalued (only the immediate score counts).
"""

from __future__ import annotations

import itertools
import math
from collections import Counter

import numpy as np

from jackdaw.engine.actions import GamePhase, SellCard

COMBOS = [c for k in range(1, 6) for c in itertools.combinations(range(8), k)]


class RoundModel:
    def __init__(self, samples: int = 6, seed: int = 0):
        self.samples = samples
        self.rng = np.random.default_rng(seed)
        self.ref = None          # copy of the run at the start of the current round
        self.ref_round = None
        self.cache = {}

    def observe(self, game) -> None:
        """Call at every decision: keeps a copy of the first hand decision of each round."""
        if game.phase == GamePhase.SELECTING_HAND and game.round != self.ref_round:
            self.ref, self.ref_round = game.freeze(), game.round
            self.cache = {}
            ids = [c.sort_id for c in game.hand] + [c.sort_id for c in game.deck]
            self.hands = [list(self.rng.choice(ids, size=min(8, len(ids)), replace=False))
                          for _ in range(self.samples)]

    # ------------------------------------------------------------------ builds
    def _value(self, sell: tuple[int, ...], keys: tuple[str, ...]) -> float:
        """Mean best score of the sampled hands with ref jokers `sell` sold and `keys` added."""
        ck = (sell, keys)
        if ck in self.cache:
            return self.cache[ck]
        total = 0.0
        for hand_ids in self.hands:
            g = self.ref.clone()
            g.roll_bound = "low"
            if g.blind is not None and g.blind.boss:
                g.debug_set_blind_disabled(True)
            for i in sorted(sell, reverse=True):
                g.step(SellCard(area="jokers", card_index=i))
            for key in keys:
                g.debug_add(key)
            g.debug_set_hand(hand_ids)
            best = 0.0
            for combo in COMBOS:
                if combo[-1] >= len(hand_ids):
                    continue
                try:
                    best = max(best, float(g.preview_play(combo).total))
                except Exception:
                    pass
            total += best
        value = max(total / max(1, len(self.hands)), 1.0)
        self.cache[ck] = value
        return value

    def _current(self, game):
        """(ref jokers to sell, keys to add, owner map) so the model's jokers match the run's.
        owner[k] for the run's joker k: ("ref", index in ref) or ("extra", key)."""
        cur = Counter(j.key for j in game.jokers)
        sell, ref_index = [], {}
        for i, j in enumerate(self.ref.jokers):
            if cur[j.key] > 0:
                cur[j.key] -= 1
                ref_index.setdefault(j.key, []).append(i)
            else:
                sell.append(i)
        extras = tuple(sorted(cur.elements()))
        owner, used = [], Counter()
        for j in game.jokers:
            lst = ref_index.get(j.key, [])
            if used[j.key] < len(lst):
                owner.append(("ref", lst[used[j.key]]))
            else:
                owner.append(("extra", j.key))
            used[j.key] += 1
        return tuple(sorted(sell)), extras, owner

    def gains(self, game, candidate_keys) -> dict[str, float]:
        """sim_gain for each candidate joker key (0.0 when no model is available yet)."""
        if self.ref is None:
            return {k: 0.0 for k in candidate_keys}
        try:
            sell, extras, _ = self._current(game)
            base = self._value(sell, extras)
            return {k: math.log(self._value(sell, tuple(sorted(extras + (k,)))) / base) for k in candidate_keys}
        except Exception:
            return {k: 0.0 for k in candidate_keys}

    def replacements(self, game, candidate_keys) -> list[tuple[float, int, str]]:
        """(gain, owned joker index, candidate key) for selling an owned joker and buying a candidate."""
        if self.ref is None:
            return []
        try:
            sell, extras, owner = self._current(game)
            base = self._value(sell, extras)
        except Exception:
            return []
        out = []
        for k, j in enumerate(game.jokers):
            if getattr(j, "eternal", False):
                continue
            kind, ref = owner[k]
            if kind == "ref":
                s, e = tuple(sorted(sell + (ref,))), extras
            else:
                rest = list(extras)
                rest.remove(ref)
                s, e = sell, tuple(rest)
            for c in candidate_keys:
                try:
                    out.append((math.log(self._value(s, tuple(sorted(e + (c,)))) / base), k, c))
                except Exception:
                    pass
        return out
