"""
Game definitions behind one small, OpenSpiel-like interface, so Kuhn and Leduc
run through exactly the same solvers.

A game exposes   initial_state()   and a state exposes
    is_terminal() / is_chance() / current_player()
    legal_actions()          -> tuple of action ids (decision nodes)
    chance_outcomes()        -> list of (action id, probability)
    child(action)            -> new state (states are immutable)
    returns()                -> (u_player0, u_player1) at terminal states
    infoset_key(player)      -> hashable string; equal keys = indistinguishable
"""
import itertools

RANKS = "JQK"


# ----------------------------------------------------------------------------
# Kuhn Poker (3 cards, 1 bet).  Actions: 0 = pass (check/fold), 1 = bet (bet/call)
# ----------------------------------------------------------------------------
_KUHN_DEALS = list(itertools.permutations([0, 1, 2], 2))
_KUHN_TERMINALS = {"pp", "bp", "bb", "pbp", "pbb"}


class KuhnState:
    __slots__ = ("cards", "hist")

    def __init__(self, cards=None, hist=""):
        self.cards, self.hist = cards, hist

    def is_terminal(self):
        return self.cards is not None and self.hist in _KUHN_TERMINALS

    def is_chance(self):
        return self.cards is None

    def current_player(self):
        return len(self.hist) % 2

    def legal_actions(self):
        return (0, 1)

    def chance_outcomes(self):
        return [(i, 1.0 / len(_KUHN_DEALS)) for i in range(len(_KUHN_DEALS))]

    def child(self, a):
        if self.cards is None:
            return KuhnState(_KUHN_DEALS[a], "")
        return KuhnState(self.cards, self.hist + "pb"[a])

    def returns(self):
        c1, c2 = self.cards
        h = self.hist
        if h == "bp":
            u = 1
        elif h == "pbp":
            u = -1
        else:
            stake = 1 if h == "pp" else 2
            u = stake if c1 > c2 else -stake
        return (u, -u)

    def infoset_key(self, player):
        return RANKS[self.cards[player]] + self.hist


class Kuhn:
    name = "kuhn"
    num_players = 2

    def initial_state(self):
        return KuhnState()


# ----------------------------------------------------------------------------
# Leduc Hold'em: 6 cards (J,Q,K x 2 suits), ante 1, one private card each,
# round 1 bet size 2, then one public card, round 2 bet size 4,
# at most 2 raises per round.  Pair with the public card beats any high card.
# Actions: 0 = fold, 1 = call/check, 2 = raise/bet
# ----------------------------------------------------------------------------
FOLD, CALL, RAISE = 0, 1, 2
_STAGE_DEAL, _STAGE_BOARD, _STAGE_PLAY, _STAGE_TERMINAL = 0, 1, 2, 3
_BET_SIZE = (2, 4)
_MAX_RAISES = 2


def _rank(card):
    return card // 2


class LeducState:
    __slots__ = ("stage", "priv", "board", "pub", "contrib",
                 "player", "raises", "acted", "rnd", "folder")

    def __init__(self, stage=_STAGE_DEAL, priv=None, board=None, pub="",
                 contrib=(1, 1), player=0, raises=0, acted=0, rnd=0, folder=-1):
        self.stage, self.priv, self.board, self.pub = stage, priv, board, pub
        self.contrib, self.player, self.raises = contrib, player, raises
        self.acted, self.rnd, self.folder = acted, rnd, folder

    # -- node type -----------------------------------------------------------
    def is_terminal(self):
        return self.stage == _STAGE_TERMINAL

    def is_chance(self):
        return self.stage in (_STAGE_DEAL, _STAGE_BOARD)

    def current_player(self):
        return self.player

    def _to_call(self):
        return self.contrib[1 - self.player] - self.contrib[self.player]

    def legal_actions(self):
        can_raise = self.raises < _MAX_RAISES
        if self._to_call() > 0:
            return (FOLD, CALL, RAISE) if can_raise else (FOLD, CALL)
        return (CALL, RAISE) if can_raise else (CALL,)

    def chance_outcomes(self):
        if self.stage == _STAGE_DEAL:
            outs = [c0 * 6 + c1 for c0 in range(6) for c1 in range(6) if c0 != c1]
            return [(a, 1.0 / len(outs)) for a in outs]
        left = [c for c in range(6) if c not in self.priv]
        return [(c, 1.0 / len(left)) for c in left]

    # -- transitions ---------------------------------------------------------
    def child(self, a):
        if self.stage == _STAGE_DEAL:
            c0, c1 = divmod(a, 6)
            return LeducState(_STAGE_PLAY, (c0, c1), None, "", (1, 1), 0, 0, 0, 0, -1)
        if self.stage == _STAGE_BOARD:
            return LeducState(_STAGE_PLAY, self.priv, a,
                              self.pub + "/" + RANKS[_rank(a)],
                              self.contrib, 0, 0, 0, 1, -1)

        p, opp = self.player, 1 - self.player
        to_call = self._to_call()
        contrib = list(self.contrib)
        pub = self.pub + "fcr"[a]
        if a == FOLD:
            return LeducState(_STAGE_TERMINAL, self.priv, self.board, pub,
                              self.contrib, p, self.raises, self.acted, self.rnd, p)
        if a == CALL:
            contrib[p] = contrib[opp]
            acted = self.acted + 1
            round_over = to_call > 0 or acted >= 2
            if not round_over:
                return LeducState(_STAGE_PLAY, self.priv, self.board, pub,
                                  tuple(contrib), opp, self.raises, acted, self.rnd, -1)
            nxt = _STAGE_BOARD if self.rnd == 0 else _STAGE_TERMINAL
            return LeducState(nxt, self.priv, self.board, pub, tuple(contrib),
                              0, 0, 0, self.rnd, -1)
        # RAISE / bet
        contrib[p] = contrib[opp] + _BET_SIZE[self.rnd]
        return LeducState(_STAGE_PLAY, self.priv, self.board, pub, tuple(contrib),
                          opp, self.raises + 1, self.acted + 1, self.rnd, -1)

    # -- payoffs / information -----------------------------------------------
    def _score(self, card):
        r = _rank(card)
        return 10 + r if r == _rank(self.board) else r

    def returns(self):
        c = self.contrib
        if self.folder >= 0:
            loser = self.folder
            r = [0, 0]
            r[1 - loser], r[loser] = c[loser], -c[loser]
            return tuple(r)
        s0, s1 = self._score(self.priv[0]), self._score(self.priv[1])
        if s0 > s1:
            return (c[1], -c[1])
        if s0 < s1:
            return (-c[0], c[0])
        return (0, 0)

    def infoset_key(self, player):
        return RANKS[_rank(self.priv[player])] + ":" + self.pub


class Leduc:
    name = "leduc"
    num_players = 2

    def initial_state(self):
        return LeducState()


GAMES = {"kuhn": Kuhn, "leduc": Leduc}
