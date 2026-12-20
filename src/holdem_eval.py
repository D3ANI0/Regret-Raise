"""
Vectorised 7-card Texas Hold'em hand evaluator (numpy).

Cards are integers 0..51 with rank = card // 4 (0 = deuce ... 12 = ace) and suit = card % 4.
`evaluate7(cards)` takes an integer array of shape (N, 7) and returns an int64 score per hand;
a larger score is a better hand and equal scores tie.  Score layout:
    category * 13**5 + r1 * 13**4 + r2 * 13**3 + r3 * 13**2 + r4 * 13 + r5
with category 0 high card, 1 pair, 2 two pair, 3 trips, 4 straight, 5 flush, 6 full house,
7 quads, 8 straight flush, and r1..r5 the tie-breaking ranks in order of importance.
Validated against the `treys` and `phevaluator` libraries in tests/test_holdem.py.
"""
import numpy as np

CATEGORY_NAMES = ["high card", "pair", "two pair", "three of a kind", "straight", "flush",
                  "full house", "four of a kind", "straight flush"]
_ARANGE13 = np.arange(13)


def _highest_bit(x):
    """Index of the highest set bit of positive integers (x > 0)."""
    return np.frexp(x.astype(np.float64))[1] - 1


def _straight_high(mask):
    """Highest rank of a straight contained in a 13-bit rank mask, -1 if none (wheel -> 3)."""
    st = mask & (mask >> 1) & (mask >> 2) & (mask >> 3) & (mask >> 4)   # bit i: ranks i..i+4 all present
    high = np.where(st > 0, _highest_bit(np.maximum(st, 1)) + 4, -1)
    wheel = (mask & 0b1000000001111) == 0b1000000001111                 # A,2,3,4,5
    return np.where((high < 0) & wheel, 3, high)


def _max_rank_excluding(cnt, *excluded):
    present = cnt > 0
    rows = np.arange(len(cnt))
    for e in excluded:
        present = present.copy()
        present[rows, np.maximum(e, 0)] &= e < 0                         # clear the excluded rank
    return np.where(present, _ARANGE13, -1).max(axis=1)


def evaluate7(cards):
    cards = np.asarray(cards).astype(np.int32, copy=False)   # int8 input would overflow the rank bit-shifts
    n = cards.shape[0]
    rank, suit = cards // 4, cards % 4
    rows = np.arange(n)

    cnt = np.zeros((n, 13), dtype=np.int8)
    smask = np.zeros((n, 4), dtype=np.int32)
    suit_count = np.zeros((n, 4), dtype=np.int8)
    for k in range(7):
        cnt[rows, rank[:, k]] += 1
        smask[rows, suit[:, k]] |= (1 << rank[:, k]).astype(np.int32)
        suit_count[rows, suit[:, k]] += 1
    rmask = smask[:, 0] | smask[:, 1] | smask[:, 2] | smask[:, 3]

    # groups ordered by (count, rank) descending
    key = np.where(cnt > 0, cnt.astype(np.int16) * 16 + _ARANGE13, -1)
    sk = -np.sort(-key, axis=1)
    top_cnt = np.where(sk >= 0, sk // 16, 0)
    top_rank = np.where(sk >= 0, sk % 16, 0)

    # flush and straight flush: only the ~3% of hands that contain a flush need the extra work
    has_flush = suit_count.max(axis=1) >= 5
    fidx = np.nonzero(has_flush)[0]
    ftop = np.full((n, 5), -1, dtype=np.int64)
    sf_high = np.full(n, -1, dtype=np.int64)
    if len(fidx):
        fmask = smask[fidx, suit_count[fidx].argmax(axis=1)]
        fbits = np.where((fmask[:, None] >> _ARANGE13 & 1) == 1, _ARANGE13, -1)
        ftop[fidx] = -np.sort(-fbits, axis=1)[:, :5]                      # five best flush ranks
        sf_high[fidx] = _straight_high(fmask)
    st_high = _straight_high(rmask)

    zero = np.zeros(n, dtype=np.int64)
    kick_quad = _max_rank_excluding(cnt, np.where(top_cnt[:, 0] == 4, top_rank[:, 0], -1))
    kick_2p = _max_rank_excluding(cnt, np.where(top_cnt[:, 0] == 2, top_rank[:, 0], -1),
                                  np.where(top_cnt[:, 1] == 2, top_rank[:, 1], -1))

    conds = [
        sf_high >= 0,
        top_cnt[:, 0] == 4,
        (top_cnt[:, 0] == 3) & (top_cnt[:, 1] >= 2),
        has_flush,
        st_high >= 0,
        top_cnt[:, 0] == 3,
        (top_cnt[:, 0] == 2) & (top_cnt[:, 1] == 2),
        top_cnt[:, 0] == 2,
    ]
    cats = [8, 7, 6, 5, 4, 3, 2, 1]
    cat = np.select(conds, cats, default=0).astype(np.int64)

    def pick(options, default):
        return np.select(conds, options, default=default).astype(np.int64)

    r = [None] * 5
    r[0] = pick([sf_high, top_rank[:, 0], top_rank[:, 0], ftop[:, 0], st_high, top_rank[:, 0],
                 top_rank[:, 0], top_rank[:, 0]], top_rank[:, 0])
    r[1] = pick([zero, kick_quad, top_rank[:, 1], ftop[:, 1], zero, top_rank[:, 1],
                 top_rank[:, 1], top_rank[:, 1]], top_rank[:, 1])
    r[2] = pick([zero, zero, zero, ftop[:, 2], zero, top_rank[:, 2], kick_2p, top_rank[:, 2]],
                top_rank[:, 2])
    r[3] = pick([zero, zero, zero, ftop[:, 3], zero, zero, zero, top_rank[:, 3]], top_rank[:, 3])
    r[4] = pick([zero, zero, zero, ftop[:, 4], zero, zero, zero, zero], top_rank[:, 4])

    score = cat * 13 ** 5
    for i in range(5):
        score = score + r[i] * 13 ** (4 - i)
    return score


def category(score):
    return np.asarray(score) // 13 ** 5
