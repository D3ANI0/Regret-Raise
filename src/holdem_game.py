"""
Card-level restricted Hold'em engine and a playable agent.

`play_hand` implements the betting rules directly (it does not use BettingTree), so agreement
with the vectorised pool evaluation is an independent check of both.  `TableAgent` plays a
strategy table in the real game: it estimates its own hand-strength bucket from the cards it can
see (Monte Carlo equity) and samples an action from the table.
"""
import numpy as np

from holdem_abstraction import bucket_of, equity_mc, preflop_class
from holdem_eval import evaluate7

POSTFLOP_BET = {1: 2, 2: 4, 3: 4}


def play_hand(cards, choose):
    """
    Play one hand.  cards: 9 ints (p0 hole, p1 hole, 5 board).  choose(player, street, hist, legal)
    returns an action in `legal` (0 fold, 1 call/check, 2 raise/bet).  Returns player 0's chips won.
    `hist` uses the same notation as BettingTree: f c r k b, with '/' between streets.
    """
    c = [1, 2]
    # ---- preflop: SB acts first, one raise to 4 allowed
    a = choose(0, 0, "", (0, 1, 2))
    if a == 0:
        return -1
    if a == 2:
        c[0] = 4
        b = choose(1, 0, "r", (0, 1))
        if b == 0:
            return 2
        c[1] = 4
        hist = "rc"
    else:
        c[0] = 2
        b = choose(1, 0, "c", (1, 2))
        if b == 1:
            hist = "ck"
        else:
            c[1] = 4
            s = choose(0, 0, "cr", (0, 1))
            if s == 0:
                return -2
            c[0] = 4
            hist = "crc"
    # ---- flop, turn, river: BB acts first, one bet per street
    for street in (1, 2, 3):
        size, hist = POSTFLOP_BET[street], hist + "/"
        a = choose(1, street, hist, (1, 2))
        if a == 2:
            c[1] += size
            r = choose(0, street, hist + "b", (0, 1))
            if r == 0:
                return -c[0]
            c[0] += size
            hist += "bc"
        else:
            s = choose(0, street, hist + "k", (1, 2))
            if s == 2:
                c[0] += size
                r = choose(1, street, hist + "kb", (0, 1))
                if r == 0:
                    return c[1]
                c[1] += size
                hist += "kbc"
            else:
                hist += "kk"
    s0 = evaluate7(np.array([list(cards[0:2]) + list(cards[4:9])]))[0]
    s1 = evaluate7(np.array([list(cards[2:4]) + list(cards[4:9])]))[0]
    return int(np.sign(s0 - s1)) * c[0]


class TableAgent:
    """Plays a strategy table in the real game, estimating buckets from the visible cards."""

    def __init__(self, tree, table, edges, class_eq, rng, rollouts=250):
        self.tree, self.table, self.edges, self.class_eq = tree, table, edges, class_eq
        self.rng, self.rollouts = rng, rollouts

    def bucket(self, hole, board, street):
        if street == 0:
            eq = float(self.class_eq[preflop_class(np.array([hole]))[0]])
        else:
            eq = float(equity_mc(np.array([hole], dtype=np.int8), np.array([board], dtype=np.int8),
                                 self.rollouts, self.rng)[0])
        return bucket_of(eq, street, self.edges)

    def chooser(self, cards, player):
        """A `choose` function for this player; buckets are computed once per street."""
        hole = list(cards[2 * player: 2 * player + 2])
        board_all = list(cards[4:9])
        cache = {}

        def choose(p, street, hist, legal):
            node = self.tree.by_key[f"{street}:{hist}"]
            rows = self.table[node.idx]
            if (rows == rows[0]).all():                      # same for every bucket: no need to estimate strength
                probs = rows[0]
            else:
                if street not in cache:
                    cache[street] = self.bucket(hole, board_all[:[0, 3, 4, 5][street]], street)
                probs = rows[cache[street]]
            w = [probs[a] for a in legal]
            return legal[self.rng.choice(len(legal), p=np.array(w) / sum(w))]

        return choose


def play_with_agents(cards, agent0, agent1):
    c0, c1 = agent0.chooser(cards, 0), agent1.chooser(cards, 1)
    return play_hand(cards, lambda p, s, h, legal: (c0 if p == 0 else c1)(p, s, h, legal))
