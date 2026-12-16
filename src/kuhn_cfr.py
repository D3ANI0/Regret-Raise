"""
Week 1: Kuhn Poker + vanilla CFR + exact exploitability.

Cards: 0=J, 1=Q, 2=K.  Actions: 0=pass (check/fold), 1=bet (bet/call).
History is a string over {'p','b'}.  Terminal histories:
    pp  -> showdown for 1      bp  -> P2 folds (P1 +1)
    bb  -> showdown for 2      pbp -> P1 folds (P1 -1)
    pbb -> showdown for 2
Information set key = own card letter + public history, e.g. "Q", "Kpb".

Run:  python src/kuhn_cfr.py   (from the repo root)
"""
import itertools
from pathlib import Path

import numpy as np

PASS, BET = 0, 1
ACTIONS = "pb"
CARD_NAMES = "JQK"
DEALS = list(itertools.permutations([0, 1, 2], 2))  # (card of P1, card of P2); 6 deals
TERMINALS = {"pp", "bp", "bb", "pbp", "pbb"}


# ----------------------------------------------------------------------------
# Game definition
# ----------------------------------------------------------------------------
def is_terminal(h):
    return h in TERMINALS


def player_to_act(h):
    return len(h) % 2


def payoff_p1(h, cards):
    """Chip payoff for Player 1 at terminal history h."""
    c1, c2 = cards
    if h == "bp":
        return 1
    if h == "pbp":
        return -1
    stake = 1 if h == "pp" else 2          # pp -> 1 chip each; bb/pbb -> 2 each
    return stake if c1 > c2 else -stake


def infoset_key(card, h):
    return CARD_NAMES[card] + h


# ----------------------------------------------------------------------------
# CFR
# ----------------------------------------------------------------------------
class Node:
    """Regret / strategy accumulators for one information set."""

    def __init__(self):
        self.regret_sum = np.zeros(2)
        self.strategy_sum = np.zeros(2)

    def strategy(self):
        """Regret matching: play proportional to positive cumulative regret."""
        pos = np.maximum(self.regret_sum, 0.0)
        s = pos.sum()
        return pos / s if s > 0 else np.full(2, 0.5)

    def average_strategy(self):
        s = self.strategy_sum.sum()
        return self.strategy_sum / s if s > 0 else np.full(2, 0.5)


class KuhnCFR:
    def __init__(self):
        self.nodes = {}

    def get_node(self, key):
        if key not in self.nodes:
            self.nodes[key] = Node()
        return self.nodes[key]

    def cfr(self, cards, h, reach):
        """
        Full-tree CFR traversal for one deal.
        reach = [pi_0, pi_1]: each player's own contribution to reaching h.
        Returns the expected utility for the player to act at h.
        (Chance probability 1/6 is omitted; it is a constant factor on every
        regret and does not change regret matching or the average strategy.)
        """
        if is_terminal(h):
            u = payoff_p1(h, cards)
            return u if player_to_act(h) == 0 else -u

        p = player_to_act(h)
        node = self.get_node(infoset_key(cards[p], h))
        strat = node.strategy()

        util = np.zeros(2)
        for a in (PASS, BET):
            new_reach = list(reach)
            new_reach[p] *= strat[a]
            util[a] = -self.cfr(cards, h + ACTIONS[a], new_reach)
        node_util = strat @ util

        # counterfactual regret: weighted by the OPPONENT's reach
        node.regret_sum += reach[1 - p] * (util - node_util)
        # average strategy: weighted by the player's OWN reach
        node.strategy_sum += reach[p] * strat
        return node_util

    def average_profile(self):
        return {k: n.average_strategy() for k, n in self.nodes.items()}

    def current_profile(self):
        """Strategy that regret matching would play NEXT (the last iterate)."""
        return {k: n.strategy() for k, n in self.nodes.items()}

    def train(self, iterations, log_points=None):
        """
        Returns a list of (iteration, avg_exploitability, last_iterate_exploitability)
        at the logged iterations.
        """
        if log_points is None:
            log_points = np.unique(np.logspace(0, np.log10(iterations), 40).astype(int))
        log_set = set(int(x) for x in log_points)
        history = []
        for t in range(1, iterations + 1):
            for cards in DEALS:
                self.cfr(cards, "", [1.0, 1.0])
            if t in log_set:
                history.append((t,
                                exploitability(self.average_profile()),
                                exploitability(self.current_profile())))
        return history


# ----------------------------------------------------------------------------
# Evaluation: expected value, exact best response, exploitability
# ----------------------------------------------------------------------------
def _strat(profile, card, h):
    return profile.get(infoset_key(card, h), np.full(2, 0.5))


def expected_value(profile):
    """Player 1's expected payoff when both players follow `profile`."""

    def rec(h, cards):
        if is_terminal(h):
            return payoff_p1(h, cards)
        p = player_to_act(h)
        s = _strat(profile, cards[p], h)
        return sum(s[a] * rec(h + ACTIONS[a], cards) for a in (PASS, BET))

    return sum(rec("", c) for c in DEALS) / len(DEALS)


def best_response_value(profile, br_player):
    """
    Expected payoff of an exact best response for `br_player` against the other
    player's fixed strategy in `profile`.

    reach maps each still-possible deal -> probability (chance x opponent) of
    arriving at the current history.  At the BR player's nodes, deals are grouped
    by the BR player's own card (= information set); one action is chosen per
    group, which is exactly the imperfect-information constraint.
    """

    def rec(h, reach):
        if is_terminal(h):
            total = 0.0
            for cards, w in reach.items():
                u = payoff_p1(h, cards)
                total += w * (u if br_player == 0 else -u)
            return total

        p = player_to_act(h)
        if p == br_player:
            groups = {}
            for cards, w in reach.items():
                groups.setdefault(cards[p], {})[cards] = w
            return sum(
                max(rec(h + ACTIONS[a], sub) for a in (PASS, BET))
                for sub in groups.values()
            )

        total = 0.0
        for a in (PASS, BET):
            new = {c: w * _strat(profile, c[p], h)[a] for c, w in reach.items()}
            total += rec(h + ACTIONS[a], new)
        return total

    return rec("", {c: 1.0 / len(DEALS) for c in DEALS})


def exploitability(profile):
    """epsilon(sigma) = 1/2 [ u1(BR1, s2) + u2(s1, BR2) ]  (eq. 10 in the monograph)."""
    return 0.5 * (best_response_value(profile, 0) + best_response_value(profile, 1))


def loglog_slope(ts, eps, t_min=100):
    """Least-squares slope of log(eps) vs log(T) for T >= t_min."""
    ts, eps = np.asarray(ts, float), np.asarray(eps, float)
    mask = (ts >= t_min) & (eps > 0)
    slope, _ = np.polyfit(np.log(ts[mask]), np.log(eps[mask]), 1)
    return slope


# ----------------------------------------------------------------------------
# Known equilibrium (Appendix B) -- used to validate the evaluation code
# ----------------------------------------------------------------------------
def known_equilibrium(alpha):
    """Equilibrium family from the monograph; alpha in [0, 1/3]."""
    def pr(bet):  # vector [P(pass), P(bet)]
        return np.array([1 - bet, bet])

    return {
        # Player 1
        "J": pr(alpha), "Q": pr(0.0), "K": pr(3 * alpha),
        "Jpb": pr(0.0), "Qpb": pr(alpha + 1 / 3), "Kpb": pr(1.0),
        # Player 2
        "Jp": pr(1 / 3), "Qp": pr(0.0), "Kp": pr(1.0),
        "Jb": pr(0.0), "Qb": pr(1 / 3), "Kb": pr(1.0),
    }


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def print_profile(profile):
    print(f"{'infoset':<8}{'P(pass/fold)':>14}{'P(bet/call)':>14}")
    order = ["J", "Q", "K", "Jpb", "Qpb", "Kpb", "Jp", "Qp", "Kp", "Jb", "Qb", "Kb"]
    for k in order:
        print(f"{k:<8}{profile[k][0]:>14.4f}{profile[k][1]:>14.4f}")


def main(iterations=100_000, make_plot=True):
    # 1. Validate the evaluator on the analytic equilibrium BEFORE trusting CFR.
    for alpha in (0.0, 1 / 6, 1 / 3):
        eq = known_equilibrium(alpha)
        print(f"alpha={alpha:.3f}  value={expected_value(eq):+.5f} "
              f"(target {-1/18:+.5f})  exploitability={exploitability(eq):.2e}")
    print()

    # 2. Train CFR.
    solver = KuhnCFR()
    history = solver.train(iterations)
    profile = solver.average_profile()

    print(f"After {iterations:,} iterations:")
    print_profile(profile)
    print(f"\nGame value for P1 : {expected_value(profile):+.5f}   (target {-1/18:+.5f})")
    print(f"Exploitability    : {exploitability(profile):.2e}  chips/hand")

    # 3. Check the equilibrium structure derived in Appendix B.
    a = profile["J"][1]
    print("\nStructure check (alpha = P1 Jack bluff):")
    print(f"  alpha            = {a:.4f}  (must lie in [0, 1/3])")
    print(f"  K bet / (3*alpha)= {profile['K'][1]:.4f} vs {3 * a:.4f}")
    print(f"  Q call after pb  = {profile['Qpb'][1]:.4f} vs alpha+1/3 = {a + 1/3:.4f}")
    print(f"  P2 J bluff (Jp)  = {profile['Jp'][1]:.4f} vs 0.3333")
    print(f"  P2 Q call (Qb)   = {profile['Qb'][1]:.4f} vs 0.3333")

    # 4. Convergence slope + plot (average strategy vs last iterate).
    ts, eps_avg, eps_last = (np.array(x) for x in zip(*history))
    slope_avg = loglog_slope(ts, eps_avg)
    slope_last = loglog_slope(ts, eps_last)
    print(f"\nLog-log slope (T >= 100): average strategy = {slope_avg:.2f}, "
          f"last iterate = {slope_last:.2f}   (theory: average <= -0.5 worst case)")

    if make_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(6.5, 4.2))
        plt.loglog(ts, eps_avg, "o-", ms=3,
                   label=f"Average strategy (slope {slope_avg:.2f})")
        plt.loglog(ts, eps_last, "s-", ms=3, alpha=0.7,
                   label=f"Last iterate (slope {slope_last:.2f})")
        plt.loglog(ts, eps_avg[0] * np.sqrt(ts[0]) / np.sqrt(ts), "k--", lw=1,
                   label=r"$O(T^{-1/2})$ reference")
        plt.axhline(0.005, color="r", ls=":", label="target 0.005")
        plt.xlabel("Iterations T")
        plt.ylabel("Exploitability (chips/hand)")
        plt.title("Kuhn Poker: vanilla CFR convergence")
        plt.legend(fontsize=8)
        plt.grid(True, which="both", alpha=0.3)
        plt.tight_layout()
        out_dir = Path(__file__).resolve().parent.parent / "results"
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / "kuhn_cfr_convergence.png"
        plt.savefig(out_path, dpi=150)
        print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
