"""
Duplicate-deal tournament (monograph Section 6.2).

For each sampled deal (c0, c1, board): hero sits in seat 0 and plays villain (payoff X);
then villain takes seat 0 with the same card c0 and hero takes seat 1 with c1 (payoff Y,
from hero's point of view).  Hero therefore holds both hands, so card luck largely cancels
in the paired score D = (X + Y) / 2, which is unbiased for hero's seat-averaged value.
"""
import math
import random

import numpy as np

from tree import expected_value


def play_hand(game, agents, deal, rng):
    """Play one hand; returns the payoff of seat 0."""
    c0, c1, board = deal
    s = game.initial_state().child(c0 * 6 + c1)
    while not s.is_terminal():
        if s.is_chance():
            s = s.child(board)
        else:
            s = s.child(agents[s.current_player()].act(s, rng))
    return s.returns()[0]


def duplicate_match(game, hero, villain, num_deals=20_000, seed=0):
    """Returns mean chips/hand for hero, its 95% CI half-width, and variance statistics."""
    rng = random.Random(seed)
    X = np.empty(num_deals)
    Y = np.empty(num_deals)
    for k in range(num_deals):
        c0, c1, board = rng.sample(range(6), 3)                  # three distinct cards of the 6
        X[k] = play_hand(game, (hero, villain), (c0, c1, board), rng)
        Y[k] = -play_hand(game, (villain, hero), (c0, c1, board), rng)
    D = 0.5 * (X + Y)
    se = D.std(ddof=1) / math.sqrt(num_deals)
    independent_var = 0.25 * (X.var(ddof=1) + Y.var(ddof=1))     # variance if X, Y were independent
    return {
        "mean": float(D.mean()), "ci95": float(1.96 * se),
        "std_per_pair": float(D.std(ddof=1)),
        "variance_reduction": float(1.0 - D.var(ddof=1) / independent_var),
        "corr_XY": float(np.corrcoef(X, Y)[0, 1]),
        "num_deals": num_deals,
    }


def exact_match_value(tree, hero, villain):
    """Exact seat-averaged chips/hand for hero (no sampling), straight from the game tree."""
    as_p0 = np.where(tree.flat_player == 0, hero, villain)
    as_p1 = np.where(tree.flat_player == 0, villain, hero)
    return 0.5 * (expected_value(tree, as_p0) - expected_value(tree, as_p1))
