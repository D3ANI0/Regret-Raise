"""Rule-based opponents for restricted Hold'em, expressed as strategy tables."""
import math

import numpy as np

from holdem_cfr import CALL, FOLD, RAISE, uniform_table


def _table(tree, n_buckets, rule):
    """rule(node, bucket) -> action; returns a deterministic table (n_dec, B, 3)."""
    tab = np.zeros((tree.n_dec, n_buckets, 3))
    for node in tree.dec:
        for b in range(n_buckets):
            tab[node.idx, b, rule(node, b, n_buckets)] = 1.0
    return tab


def _always_call(node, b, B):
    return CALL


def _always_raise(node, b, B):
    return RAISE if RAISE in node.actions else CALL


def _tag(node, b, B):
    """Tight-aggressive: raise the top 40% of hands, continue with the top 70%, fold the rest."""
    if RAISE in node.actions and b >= math.ceil(0.6 * B):
        return RAISE
    if FOLD in node.actions:
        return CALL if b >= math.ceil(0.3 * B) else FOLD
    return CALL


def baseline_tables(tree, n_buckets):
    return {
        "Random": uniform_table(tree, n_buckets),
        "Always-Call": _table(tree, n_buckets, _always_call),
        "Always-Raise": _table(tree, n_buckets, _always_raise),
        "TAG": _table(tree, n_buckets, _tag),
    }
