"""
Opponents and agents for the Week 4 tournament.

Every agent, including the rule-based bots, is a *behavioural strategy over information
sets* (a flat policy vector on the compiled tree).  That means any matchup can be
evaluated exactly with `tree.expected_value`, which gives ground truth for validating
the sampled duplicate-deal arena.

The bot rules (Random, Always-Call, Tight-Aggressive) follow the baseline set used in an
independent Week 3 implementation; Always-Raise is added here.
"""
import numpy as np

from games import FOLD, CALL, RAISE, RANKS


def parse_key(key):
    """'Q:cr/Kc' -> (rank of own card, board rank or None, round, facing a bet?)."""
    rank = RANKS.index(key[0])
    pub = key.split(":", 1)[1]
    if "/" in pub:
        _, rest = pub.split("/", 1)
        board, current = RANKS.index(rest[0]), rest[1:]
        rnd = 1
    else:
        board, current, rnd = None, pub, 0
    return rank, board, rnd, current.endswith("r")


def _raise_or_call(legal):
    return RAISE if RAISE in legal else CALL


def _fold_or_call(legal):
    return FOLD if FOLD in legal else CALL


def rule_always_call(key, legal):
    return CALL


def rule_always_raise(key, legal):
    return _raise_or_call(legal)


def rule_tag(key, legal):
    """Tight-aggressive: raise strong hands, call medium ones, fold weak ones to a bet."""
    rank, board, rnd, _ = parse_key(key)
    if rnd == 0:
        return _raise_or_call(legal) if rank >= 1 else _fold_or_call(legal)
    if rank == board or rank == 2:                    # pair with the board, or a King
        return _raise_or_call(legal)
    if rank == 1:
        return CALL
    return _fold_or_call(legal)


def policy_from_rule(tree, rule):
    """Deterministic flat policy from a function (key, legal actions) -> action."""
    pol = np.zeros(tree.F)
    for i, (_, key) in enumerate(tree.info_keys):
        legal = tree.info_actions[i]
        a = rule(key, legal)
        if a not in legal:
            raise ValueError(f"Rule chose illegal action {a} at {key}: {legal}")
        pol[tree.info_offset[i] + legal.index(a)] = 1.0
    return pol


def baseline_policies(tree):
    from tree import uniform_policy
    return {
        "Random": uniform_policy(tree),
        "Always-Call": policy_from_rule(tree, rule_always_call),
        "Always-Raise": policy_from_rule(tree, rule_always_raise),
        "TAG": policy_from_rule(tree, rule_tag),
    }


def validate_policy(tree, policy):
    """Return a finite, nonnegative flat probability vector aligned to the tree."""
    policy = np.asarray(policy, dtype=np.float64)
    if policy.shape != (tree.F,):
        raise ValueError(f"Expected policy shape {(tree.F,)}, got {policy.shape}")
    if not np.isfinite(policy).all() or (policy < 0).any():
        raise ValueError("Policy must contain finite, nonnegative probabilities.")
    if not np.allclose(np.add.reduceat(policy, tree.info_offset), 1.0,
                       rtol=0.0, atol=1e-6):
        raise ValueError("Action probabilities must sum to one in each information set.")
    return policy


class PolicyAgent:
    """Plays a flat policy: looks up the infoset's action probabilities and samples."""

    def __init__(self, tree, policy):
        policy = validate_policy(tree, policy)
        self.table = {}
        for i, (player, key) in enumerate(tree.info_keys):
            o, acts = tree.info_offset[i], tree.info_actions[i]
            self.table[(player, key)] = (acts, [float(policy[o + k]) for k in range(len(acts))])

    def act(self, state, rng):
        p = state.current_player()
        acts, probs = self.table[(p, state.infoset_key(p))]
        return rng.choices(acts, probs)[0]
