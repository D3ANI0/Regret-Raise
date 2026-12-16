"""
Tabular CFR family on a compiled tree: vanilla CFR, CFR+, Linear CFR, Discounted CFR.

All four share one traversal that returns, for every (infoset, action) slot,
  r  = instantaneous counterfactual regret      (eq. 12)
  s  = reach-weighted strategy contribution     (eq. 15 numerator)
and differ only in how r and s are accumulated.
"""
import numpy as np

from tree import (edge_sigma, reach_probs, utilities, regret_matching, normalize)

VARIANTS = ("cfr", "cfr+", "lcfr", "dcfr")


def traverse(tree, sigma):
    es = edge_sigma(tree, sigma)
    pi0, pi1, pic = reach_probs(tree, es)
    u = utilities(tree, es)
    par, ch, ia, actor = tree.dec_par, tree.dec_ch, tree.dec_ia, tree.dec_actor
    cf_reach = pic[par] * np.where(actor == 0, pi1[par], pi0[par])      # pi_{-i}
    own_reach = np.where(actor == 0, pi0[par], pi1[par])                # pi_i
    regret = np.bincount(ia, weights=cf_reach * tree.dec_sign * (u[ch] - u[par]),
                         minlength=tree.F)
    strat = np.bincount(ia, weights=own_reach * es[tree.e_ia >= 0], minlength=tree.F)
    return regret, strat


class TabularCFR:
    def __init__(self, tree, variant="cfr", alpha=1.5, beta=0.0, gamma=2.0,
                 alternating=None):
        assert variant in VARIANTS
        self.tree, self.variant = tree, variant
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        # CFR+ is defined with alternating updates (Tammelin, 2014)
        self.alternating = (variant == "cfr+") if alternating is None else alternating
        self.R = np.zeros(tree.F)
        self.S = np.zeros(tree.F)
        self.t = 0
        self.nodes_touched = 0

    def current_policy(self):
        return regret_matching(self.tree, self.R)

    def average_policy(self):
        return normalize(self.tree, self.S)

    def _update(self, r, s, mask, t):
        R, S, v = self.R, self.S, self.variant
        if v == "cfr":
            R[mask] += r[mask]
            S[mask] += s[mask]
        elif v == "cfr+":
            R[mask] = np.maximum(R[mask] + r[mask], 0.0)
            S[mask] += t * s[mask]
        elif v == "lcfr":
            R[mask] += t * r[mask]
            S[mask] += t * s[mask]
        else:  # dcfr: discount old regrets / strategy sums, then add the new ones
            a, b = t ** self.alpha, t ** self.beta
            d = np.where(R[mask] > 0, a / (a + 1.0), b / (b + 1.0))
            R[mask] = R[mask] * d + r[mask]
            S[mask] = S[mask] * ((t - 1.0) / t) ** self.gamma + s[mask]

    def step(self):
        self.t += 1
        tree = self.tree
        if self.alternating:
            for p in (0, 1):
                r, s = traverse(tree, self.current_policy())
                self._update(r, s, tree.flat_player == p, self.t)
                self.nodes_touched += tree.n_nodes
        else:
            r, s = traverse(tree, self.current_policy())
            self._update(r, s, np.ones(tree.F, dtype=bool), self.t)
            self.nodes_touched += tree.n_nodes
