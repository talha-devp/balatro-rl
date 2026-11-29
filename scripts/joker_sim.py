"""Simulation-based joker value: what a joker adds to the scores of sampled hands.

The simulator is used as a model (model-based evaluation): at the start of each round we keep a
copy of the run (`RoundModel.observe`). To value a joker in the shop, we take that copy, add the
jokers bought since then and the candidate, turn the boss effect off, deal M sampled 8-card hands
from the full deck and score the best play of each with the engine (`preview_play`, chance rolls
at their least lucky value). The feature is the log ratio of mean best scores with and without
the candidate:

    sim_gain(j) = log( mean_m best(h_m | jokers + j) / mean_m best(h_m | jokers) )

All candidates of one shop visit are scored on the same sampled hands (common random numbers).
Conditional jokers (suit, rank, face cards, hand type ...) are valued correctly, which printed
numbers cannot do.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter

import numpy as np

from jackdaw.engine.actions import GamePhase

COMBOS = [c for k in range(1, 6) for c in itertools.combinations(range(8), k)]


class RoundModel:
    def __init__(self, samples: int = 6, seed: int = 0):
        self.samples = samples
        self.rng = np.random.default_rng(seed)
        self.ref = None          # copy of the run at the start of the current round
        self.ref_round = None
        self.cache = {}          # (shop visit key, joker keys) -> mean best score

    def observe(self, game) -> None:
        """Call at hand decisions: keeps a copy of the first decision state of each round."""
        if game.phase == GamePhase.SELECTING_HAND and game.round != self.ref_round:
            self.ref, self.ref_round = game.freeze(), game.round
            self.cache = {}
            ids = [c.sort_id for c in game.hand] + [c.sort_id for c in game.deck]
            self.hands = [list(self.rng.choice(ids, size=min(8, len(ids)), replace=False))
                          for _ in range(self.samples)]

    def _mean_best(self, extra_keys: tuple[str, ...]) -> float:
        if extra_keys in self.cache:
            return self.cache[extra_keys]
        total = 0.0
        for hand_ids in self.hands:
            g = self.ref.clone()
            g.roll_bound = "low"
            if g.blind is not None and g.blind.boss:
                g.debug_set_blind_disabled(True)
            for key in extra_keys:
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
        value = total / max(1, len(self.hands))
        self.cache[extra_keys] = value
        return value

    def gains(self, game, candidate_keys) -> dict[str, float]:
        """sim_gain for each candidate joker key (0.0 when no model is available yet)."""
        if self.ref is None:
            return {k: 0.0 for k in candidate_keys}
        bought = Counter(j.key for j in game.jokers) - Counter(j.key for j in self.ref.jokers)
        base_keys = tuple(sorted(bought.elements()))
        base = max(self._mean_best(base_keys), 1.0)
        out = {}
        for key in candidate_keys:
            try:
                out[key] = math.log(max(self._mean_best(tuple(sorted(base_keys + (key,)))), 1.0) / base)
            except Exception:
                out[key] = 0.0
        return out
