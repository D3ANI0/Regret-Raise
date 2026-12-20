"""
Restricted heads-up Hold'em: betting tree, vector-form CFR over a pool of deals, a bucket-response
diagnostic, and matchup evaluation.

Rules (player 0 = small blind / button, player 1 = big blind):
  * blinds 1 and 2.  Preflop the SB acts first and may fold, call or raise to 4; after a limp the
    BB may check or raise to 4; a raise can only be called or folded (one raise per hand preflop).
  * flop, turn, river: the BB acts first; the first bettor bets 2 / 4 / 4 (one bet per street),
    which can only be called or folded.  Showdown after the river: best 5 of 7 cards wins.
Actions: 0 fold, 1 call / check, 2 raise / bet.

A strategy table has shape (n_decision_nodes, n_buckets, 3): the probability of each action at a
decision node for a player whose hand-strength bucket on that street is `b`.  A *pool* supplies the
chance distribution: every deal carries both players' buckets and the true showdown outcome, so one
walk of the (small) betting tree handles all deals at once with numpy.
"""
import numpy as np

FOLD, CALL, RAISE = 0, 1, 2
POSTFLOP_BET = {1: 2, 2: 4, 3: 4}


class BNode:
    __slots__ = ("kind", "player", "street", "c", "actions", "children", "idx", "hist", "folder")

    def __init__(self, kind, player=-1, street=-1, c=(0, 0), actions=(), hist="", folder=-1):
        self.kind, self.player, self.street, self.c = kind, player, street, c
        self.actions, self.hist, self.folder = tuple(actions), hist, folder
        self.children, self.idx = [], -1


class BettingTree:
    def __init__(self):
        self.dec = []                       # decision nodes in creation order; node.idx = position
        self.root = self._preflop()
        self.n_dec = len(self.dec)
        self.mask = np.zeros((self.n_dec, 3), dtype=bool)
        for n in self.dec:
            self.mask[n.idx, list(n.actions)] = True
        self.player = np.array([n.player for n in self.dec])
        self.keys = [f"{n.street}:{n.hist}" for n in self.dec]
        self.by_key = {k: n for k, n in zip(self.keys, self.dec)}

    # -- construction -----------------------------------------------------------------
    def _decision(self, player, street, c, hist, actions):
        n = BNode("dec", player, street, c, actions, hist)
        n.idx = len(self.dec)
        self.dec.append(n)
        return n

    def _fold(self, folder, c, hist):
        return BNode("fold", c=c, hist=hist, folder=folder)

    def _next_street(self, street, c, hist):
        if street == 4:
            return BNode("show", c=c, hist=hist)
        return self._postflop(street, c, hist + "/")

    def _preflop(self):
        sb = self._decision(0, 0, (1, 2), "", (FOLD, CALL, RAISE))
        # SB folds
        sb.children.append(self._fold(0, (1, 2), "f"))
        # SB limps -> BB checks or raises
        bb = self._decision(1, 0, (2, 2), "c", (CALL, RAISE))
        bb.children.append(self._next_street(1, (2, 2), "ck"))
        sb2 = self._decision(0, 0, (2, 4), "cr", (FOLD, CALL))
        sb2.children.append(self._fold(0, (2, 4), "crf"))
        sb2.children.append(self._next_street(1, (4, 4), "crc"))
        bb.children.append(sb2)
        sb.children.append(bb)
        # SB raises to 4 -> BB folds or calls
        bb2 = self._decision(1, 0, (4, 2), "r", (FOLD, CALL))
        bb2.children.append(self._fold(1, (4, 2), "rf"))
        bb2.children.append(self._next_street(1, (4, 4), "rc"))
        sb.children.append(bb2)
        return sb

    def _postflop(self, street, c, hist):
        b = POSTFLOP_BET[street]
        c0, c1 = c
        bb = self._decision(1, street, c, hist, (CALL, RAISE))
        # BB checks
        sb = self._decision(0, street, c, hist + "k", (CALL, RAISE))
        sb.children.append(self._next_street(street + 1, c, hist + "kk"))
        bb_f = self._decision(1, street, (c0 + b, c1), hist + "kb", (FOLD, CALL))
        bb_f.children.append(self._fold(1, (c0 + b, c1), hist + "kbf"))
        bb_f.children.append(self._next_street(street + 1, (c0 + b, c1 + b), hist + "kbc"))
        sb.children.append(bb_f)
        bb.children.append(sb)
        # BB bets
        sb_f = self._decision(0, street, (c0, c1 + b), hist + "b", (FOLD, CALL))
        sb_f.children.append(self._fold(0, (c0, c1 + b), hist + "bf"))
        sb_f.children.append(self._next_street(street + 1, (c0 + b, c1 + b), hist + "bc"))
        bb.children.append(sb_f)
        return bb


# ----------------------------------------------------------------------------
# strategy tables
# ----------------------------------------------------------------------------
def regret_matching(tree, R):
    pos = np.maximum(R, 0.0) * tree.mask[:, None, :]
    tot = pos.sum(axis=2, keepdims=True)
    unif = tree.mask[:, None, :] / tree.mask.sum(axis=1)[:, None, None]
    return np.where(tot > 0, pos / np.where(tot > 0, tot, 1.0), unif)


def normalize(tree, S):
    tot = S.sum(axis=2, keepdims=True)
    unif = tree.mask[:, None, :] / tree.mask.sum(axis=1)[:, None, None]
    return np.where(tot > 0, S / np.where(tot > 0, tot, 1.0), unif)


def uniform_table(tree, n_buckets):
    return np.broadcast_to(tree.mask[:, None, :] / tree.mask.sum(axis=1)[:, None, None],
                           (tree.n_dec, n_buckets, 3)).copy()


class Deals:
    """Buckets and outcomes of a batch of deals, arranged for the tree walkers."""

    def __init__(self, buckets, outcome, n_buckets):
        self.n = len(outcome)
        self.B = n_buckets
        self.bk = [[np.ascontiguousarray(buckets[:, p, s]).astype(np.intp) for s in range(4)] for p in (0, 1)]
        self.outcome = outcome.astype(np.float64)

    def subset(self, idx):
        d = Deals.__new__(Deals)
        d.n, d.B = len(idx), self.B
        d.bk = [[a[idx] for a in row] for row in self.bk]
        d.outcome = self.outcome[idx]
        return d


def _terminal_u0(node, deals):
    if node.kind == "fold":
        u = -float(node.c[0]) if node.folder == 0 else float(node.c[1])
        return np.full(deals.n, u)
    return deals.outcome * float(node.c[0])          # showdown: contributions are equal


# ----------------------------------------------------------------------------
# evaluation of fixed strategies
# ----------------------------------------------------------------------------
def payoff_vector(tree, tabs, deals):
    """Player 0's payoff on every deal when player p plays tabs[p] at its decision nodes."""
    def walk(node):
        if node.kind != "dec":
            return _terminal_u0(node, deals)
        sig = tabs[node.player][node.idx][deals.bk[node.player][node.street]]
        v = 0.0
        for a, child in zip(node.actions, node.children):
            v = v + sig[:, a] * walk(child)
        return v
    return walk(tree.root)


def duplicate_scores(tree, hero, villain, deals):
    """Return two per-deal expected scores for hero, in seat 0 and seat 1."""
    x = payoff_vector(tree, (hero, villain), deals)           # hero is player 0
    y = -payoff_vector(tree, (villain, hero), deals)          # hero is player 1
    return x, y


def exact_value(tree, hero, villain, deals):
    x, y = duplicate_scores(tree, hero, villain, deals)
    return float(0.5 * (x.mean() + y.mean()))


def best_response_value(tree, tab, br, deals, return_table=False):
    """Payoff of a backward-greedy bucket response to the fixed opponent.
    With imperfect recall, own reach can vary within a bucket; this recursion
    is not a certificate of a globally optimal response. The returned feasible
    deterministic table can be evaluated on a separate pool."""
    opp = 1 - br
    sign = 1.0 if br == 0 else -1.0
    br_table = np.zeros((tree.n_dec, deals.B, 3))

    def walk(node, opp_reach):
        if node.kind != "dec":
            return sign * _terminal_u0(node, deals)
        street = node.street
        if node.player == br:
            vals = [walk(ch, opp_reach) for ch in node.children]
            b = deals.bk[br][street]
            q = np.stack([np.bincount(b, weights=opp_reach * v, minlength=deals.B) for v in vals], axis=1)
            best = q.argmax(axis=1)                          # best action index per bucket
            for k, a in enumerate(node.actions):
                br_table[node.idx, best == k, a] = 1.0
            return np.choose(best[b], vals)
        sig = tab[node.idx][deals.bk[opp][street]]
        v = 0.0
        for a, ch in zip(node.actions, node.children):
            v = v + sig[:, a] * walk(ch, opp_reach * sig[:, a])
        return v

    value = float(walk(tree.root, np.ones(deals.n)).mean())
    return (value, br_table) if return_table else value


def cross_fit_exploitability(tree, tab, fit, evaluate):
    """
    Fit backward-greedy response tables on one pool and score them on another.
    Conditional on the fitted tables, the score is an out-of-sample estimate of
    their payoff sum divided by two, not an unbiased estimate of optimal
    exploitability. Signed finite-sample estimates can be negative.
    """
    _, br0 = best_response_value(tree, tab, 0, fit, return_table=True)
    _, br1 = best_response_value(tree, tab, 1, fit, return_table=True)
    v0 = payoff_vector(tree, (br0, tab), evaluate).mean()          # player 0 plays its best response
    v1 = -payoff_vector(tree, (tab, br1), evaluate).mean()         # player 1 plays its best response
    return float(0.5 * (v0 + v1))


def exploitability(tree, tab, deals):
    """Legacy name: half the sum of backward-greedy bucket-response values. Not certified exploitability."""
    return 0.5 * (best_response_value(tree, tab, 0, deals) + best_response_value(tree, tab, 1, deals))


# ----------------------------------------------------------------------------
# CFR over the pool
# ----------------------------------------------------------------------------
class HoldemCFR:
    def __init__(self, tree, deals, variant="dcfr", alpha=1.5, beta=0.0, gamma=2.0, alternating=True):
        assert variant in ("cfr", "cfr+", "lcfr", "dcfr")
        self.tree, self.deals, self.variant = tree, deals, variant
        self.alpha, self.beta, self.gamma, self.alternating = alpha, beta, gamma, alternating
        shape = (tree.n_dec, deals.B, 3)
        self.R, self.S = np.zeros(shape), np.zeros(shape)
        self.t = 0

    def current(self):
        return regret_matching(self.tree, self.R)

    def average(self):
        return normalize(self.tree, self.S)

    def _traverse(self, tab, deals):
        tree = self.tree
        IR, IS = np.zeros_like(self.R), np.zeros_like(self.S)
        B = deals.B

        def walk(node, r0, r1):
            if node.kind != "dec":
                return _terminal_u0(node, deals)
            p, street = node.player, node.street
            b = deals.bk[p][street]
            sig = tab[node.idx][b]
            us = []
            for a, child in zip(node.actions, node.children):
                if p == 0:
                    us.append(walk(child, r0 * sig[:, a], r1))
                else:
                    us.append(walk(child, r0, r1 * sig[:, a]))
            u = 0.0
            for a, ua in zip(node.actions, us):
                u = u + sig[:, a] * ua
            opp_reach, own_reach = (r1, r0) if p == 0 else (r0, r1)
            sign = 1.0 if p == 0 else -1.0
            for a, ua in zip(node.actions, us):
                IR[node.idx, :, a] = np.bincount(b, weights=opp_reach * sign * (ua - u), minlength=B)
                IS[node.idx, :, a] = np.bincount(b, weights=own_reach * sig[:, a], minlength=B)
            return u

        ones = np.ones(deals.n)
        walk(tree.root, ones, ones)
        scale = 1.0 / deals.n
        return IR * scale, IS * scale

    def _update(self, ir, is_, nodes_mask, t):
        m = nodes_mask[:, None, None]
        R, S, v = self.R, self.S, self.variant
        if v == "cfr":
            self.R = np.where(m, R + ir, R); self.S = np.where(m, S + is_, S)
        elif v == "cfr+":
            self.R = np.where(m, np.maximum(R + ir, 0.0), R); self.S = np.where(m, S + t * is_, S)
        elif v == "lcfr":
            self.R = np.where(m, R + t * ir, R); self.S = np.where(m, S + t * is_, S)
        else:
            a, b = t ** self.alpha, t ** self.beta
            disc = np.where(R > 0, a / (a + 1.0), b / (b + 1.0))
            self.R = np.where(m, R * disc + ir, R)
            self.S = np.where(m, S * ((t - 1.0) / t) ** self.gamma + is_, S)

    def step(self, batch=None):
        """One iteration on the whole pool, or on `batch` (an index array) of it."""
        self.t += 1
        deals = self.deals if batch is None else self.deals.subset(batch)
        players = (0, 1) if self.alternating else (None,)
        for p in players:
            ir, is_ = self._traverse(self.current(), deals)
            nodes = np.ones(self.tree.n_dec, dtype=bool) if p is None else (self.tree.player == p)
            self._update(ir, is_, nodes, self.t)
