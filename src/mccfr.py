"""
External-sampling Monte Carlo CFR (Lanctot et al., 2009) on the state interface.

For the traversing player all actions are explored; chance and opponent actions are
sampled.  Importance weights cancel (eq. 18-19), so the regret estimate is unbiased.
The average strategy is accumulated at the *opponent's* nodes, whose visit frequency
is already proportional to the opponent's own reach probability.
"""
import random

import numpy as np


def _regret_matching(R):
    pos = [x if x > 0 else 0.0 for x in R]
    tot = sum(pos)
    n = len(R)
    return [x / tot for x in pos] if tot > 0 else [1.0 / n] * n


class ExternalSamplingMCCFR:
    def __init__(self, game, weighting="uniform", seed=0):
        assert weighting in ("uniform", "linear")
        self.game, self.weighting = game, weighting
        self.rng = random.Random(seed)
        self.nodes = {}               # (player, key) -> [regret list, strategy-sum list]
        self.t = 0
        self.nodes_touched = 0

    def step(self):
        self.t += 1
        for traverser in (0, 1):
            self._traverse(self.game.initial_state(), traverser)

    def _traverse(self, s, traverser):
        self.nodes_touched += 1
        if s.is_terminal():
            return s.returns()[traverser]
        if s.is_chance():
            outs = s.chance_outcomes()
            a = self.rng.choices([o[0] for o in outs], [o[1] for o in outs])[0]
            return self._traverse(s.child(a), traverser)

        p = s.current_player()
        acts = s.legal_actions()
        key = (p, s.infoset_key(p))
        node = self.nodes.get(key)
        if node is None:
            node = self.nodes[key] = [[0.0] * len(acts), [0.0] * len(acts)]
        strat = _regret_matching(node[0])
        w = self.t if self.weighting == "linear" else 1.0

        if p == traverser:
            vals = [self._traverse(s.child(a), traverser) for a in acts]
            v = sum(q * x for q, x in zip(strat, vals))
            R = node[0]
            for i, x in enumerate(vals):
                R[i] += w * (x - v)
            return v
        S = node[1]
        for i, q in enumerate(strat):
            S[i] += w * q
        a = self.rng.choices(acts, strat)[0]
        return self._traverse(s.child(a), traverser)

    def average_policy(self, tree):
        """Flat policy vector aligned with `tree` (uniform at unvisited infosets)."""
        x = np.zeros(tree.F)
        for key, (_, S) in self.nodes.items():
            i = tree.index.get(key)
            if i is not None:
                x[tree.info_offset[i]: tree.info_offset[i] + tree.info_nact[i]] = S
        from tree import normalize
        return normalize(tree, x)
