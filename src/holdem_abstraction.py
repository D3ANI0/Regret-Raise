"""
Hand-strength abstraction for restricted Hold'em.

A player's private information on each street is reduced to a *bucket*: the quantile of their
equity (probability of winning, ties counting half, against a uniformly random opponent hand
with a random completion of the board).  Buckets are equal-mass quantiles of that equity on
a training pool of random deals, one set of cut points per street (preflop, flop, turn, river).

A `Pool` is a set of random deals (hole cards for both players and a 5-card board) together
with every player's equity and bucket on each street and the true showdown outcome.  It is the
chance distribution of the abstract game: solving and evaluating on a pool is exact for that
sample, and a held-out pool measures how well it generalises.
"""
import numpy as np

from holdem_eval import evaluate7

STREETS = ("preflop", "flop", "turn", "river")
BOARD_LEN = (0, 3, 4, 5)


# ----------------------------------------------------------------------------
# dealing and Monte Carlo equity
# ----------------------------------------------------------------------------
def sample_deals(n, rng):
    """n random deals: columns 0-1 = player 0 hole, 2-3 = player 1 hole, 4-8 = board."""
    return np.argsort(rng.random((n, 52)), axis=1)[:, :9].astype(np.int8)


def _draw_distinct(known, d, rng):
    """For each row of `known` (m, k), draw d distinct cards that are not in that row."""
    m = known.shape[0]
    out = np.empty((m, d), dtype=np.int8)
    bad = np.ones(m, dtype=bool)
    while bad.any():
        idx = np.nonzero(bad)[0]
        # Redraw every invalid row, including when all rows are invalid.
        out[idx] = rng.integers(0, 52, (len(idx), d))
        cur = out[idx]
        both = np.concatenate([known[idx], cur], axis=1)
        srt = np.sort(both, axis=1)
        valid = (srt[:, 1:] != srt[:, :-1]).all(axis=1)
        bad[idx] = ~valid
    return out


def equity_mc(hole, board, rollouts, rng, chunk=1500):
    """
    Equity vs a random opponent hand and a random completion of the board.
    hole: (m, 2); board: (m, k) with k in {3, 4, 5}.  Returns (m,) float32.
    """
    m, k = hole.shape[0], board.shape[1]
    need_board = 5 - k
    eq = np.empty(m, dtype=np.float32)
    for s in range(0, m, chunk):
        h, b = hole[s:s + chunk], board[s:s + chunk]
        mm = len(h)
        h_r, b_r = np.repeat(h, rollouts, axis=0), np.repeat(b, rollouts, axis=0)
        draws = _draw_distinct(np.concatenate([h_r, b_r], axis=1), 2 + need_board, rng)
        opp, rest = draws[:, :2], draws[:, 2:]
        mine = np.concatenate([h_r, b_r, rest], axis=1)
        theirs = np.concatenate([opp, b_r, rest], axis=1)
        sc = evaluate7(np.concatenate([mine, theirs], axis=0))
        a, o = sc[:mm * rollouts], sc[mm * rollouts:]
        res = (a > o) + 0.5 * (a == o)
        eq[s:s + mm] = res.reshape(mm, rollouts).mean(axis=1)
    return eq


# ----------------------------------------------------------------------------
# preflop: 169 strategically distinct starting hands
# ----------------------------------------------------------------------------
def preflop_class(hole):
    """Class id 0..168 for hole cards (m, 2): 13 pairs, 78 suited, 78 offsuit."""
    hole = np.asarray(hole).astype(np.int32)              # int8 would overflow hi * (hi - 1) for aces
    r = hole // 4
    s = hole % 4
    hi, lo = r.max(axis=1), r.min(axis=1)
    suited = s[:, 0] == s[:, 1]
    tri = hi * (hi - 1) // 2 + lo
    return np.where(hi == lo, hi, np.where(suited, 13 + tri, 13 + 78 + tri)).astype(np.int16)


def preflop_class_table(rollouts, rng):
    """Equity of every class vs a random hand (one representative hole each)."""
    reps = np.zeros((169, 2), dtype=np.int8)
    for hi in range(13):
        for lo in range(hi + 1):
            if hi == lo:
                reps[hi] = (hi * 4, hi * 4 + 1)
            else:
                tri = hi * (hi - 1) // 2 + lo
                reps[13 + tri] = (hi * 4, lo * 4)                 # suited: same suit 0
                reps[13 + 78 + tri] = (hi * 4, lo * 4 + 1)         # offsuit
    out = np.empty(169, dtype=np.float32)
    for i in range(169):
        # equity of class i with an empty board: complete 5 board cards + opponent randomly
        h = np.repeat(reps[i][None], rollouts, axis=0)
        draws = _draw_distinct(h, 7, rng)
        opp, board = draws[:, :2], draws[:, 2:]
        sc = evaluate7(np.concatenate([np.concatenate([h, board], 1), np.concatenate([opp, board], 1)]))
        a, o = sc[:rollouts], sc[rollouts:]
        out[i] = ((a > o) + 0.5 * (a == o)).mean()
    return out


# ----------------------------------------------------------------------------
# pools
# ----------------------------------------------------------------------------
def make_pool(n, rng, class_eq, rollouts=250):
    """Deals plus per-player, per-street equity (n, 2, 4) and the showdown outcome (n,)."""
    cards = sample_deals(n, rng)
    eq = np.zeros((n, 2, 4), dtype=np.float32)
    for p in (0, 1):
        hole = cards[:, 2 * p: 2 * p + 2]
        eq[:, p, 0] = class_eq[preflop_class(hole)]
        for st in (1, 2, 3):
            eq[:, p, st] = equity_mc(hole, cards[:, 4:4 + BOARD_LEN[st]], rollouts, rng)
    s0 = evaluate7(np.concatenate([cards[:, 0:2], cards[:, 4:9]], axis=1))
    s1 = evaluate7(np.concatenate([cards[:, 2:4], cards[:, 4:9]], axis=1))
    outcome = np.sign(s0 - s1).astype(np.int8)                   # +1 player 0 wins, 0 tie, -1 player 1 wins
    return {"cards": cards, "equity": eq, "outcome": outcome}


def bucket_edges(pool, n_buckets):
    """Equal-mass cut points per street from a (training) pool: array (4, n_buckets - 1)."""
    qs = np.linspace(0, 1, n_buckets + 1)[1:-1]
    return np.stack([np.quantile(pool["equity"][:, :, st].ravel(), qs) for st in range(4)])


def assign_buckets(pool, edges):
    """Bucket ids (n, 2, 4) int8 for a pool given cut points."""
    eq = pool["equity"]
    out = np.empty(eq.shape, dtype=np.int8)
    for st in range(4):
        out[:, :, st] = np.searchsorted(edges[st], eq[:, :, st], side="right")
    return out


def bucket_of(equity, street, edges):
    """Bucket of a single equity value on a street."""
    return int(np.searchsorted(edges[street], equity, side="right"))
