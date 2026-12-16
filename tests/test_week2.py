"""Week 2 tests: Leduc rules, compiled-tree evaluation, CFR variants, MCCFR."""
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from cfr import TabularCFR                                           # noqa: E402
from games import FOLD, CALL, RAISE, Kuhn, Leduc                     # noqa: E402
from kuhn_cfr import KuhnCFR, known_equilibrium                      # noqa: E402
from kuhn_cfr import exploitability as kuhn_exploitability           # noqa: E402
from mccfr import ExternalSamplingMCCFR                              # noqa: E402
from tree import (build_tree, exploitability, expected_value,        # noqa: E402
                  uniform_policy)


@pytest.fixture(scope="module")
def leduc_tree():
    return build_tree(Leduc())


@pytest.fixture(scope="module")
def kuhn_tree():
    return build_tree(Kuhn())


def play(*actions):
    s = Leduc().initial_state()
    for a in actions:
        s = s.child(a)
    return s


# --- Leduc rules -------------------------------------------------------------
def test_leduc_structure(leduc_tree):
    assert leduc_tree.n_infosets == 288          # rank-abstracted (suits ignored)
    assert len(Leduc().initial_state().chance_outcomes()) == 30


def test_fold_after_bet():
    s = play(0 * 6 + 4, RAISE, FOLD)             # P0 bets 2, P1 folds
    assert s.is_terminal() and s.returns() == (1, -1)


def test_showdown_high_card_and_pair():
    # J (card 0) vs K (card 4), check-check, board Q (card 2), check-check
    s = play(0 * 6 + 4, CALL, CALL, 2, CALL, CALL)
    assert s.is_terminal() and s.returns() == (-1, 1)
    # same hands, board J: P0 pairs the board and beats the King
    s = play(0 * 6 + 4, CALL, CALL, 1, CALL, CALL)
    assert s.returns() == (1, -1)


def test_raise_war_then_fold():
    # round 1: bet, raise, call -> 5 chips each; round 2: bet 4, raise 4, P0 folds
    s = play(0 * 6 + 4, RAISE, RAISE, CALL, 2, RAISE, RAISE, FOLD)
    assert s.is_terminal() and s.returns() == (-9, 9)


def test_raise_cap_is_two():
    s = play(0 * 6 + 4, RAISE, RAISE)            # P0 now faces 2 raises
    assert s.legal_actions() == (FOLD, CALL)


# --- compiled tree vs. the Week 1 Kuhn code ------------------------------------
def test_kuhn_tree_matches_week1_cfr_with_frozen_strategies(kuhn_tree, monkeypatch):
    """
    Week 1's solver refreshes strategies after every deal inside an iteration; the
    tree solver does the textbook synchronous update (one fixed sigma^t per
    iteration).  Freezing Week 1's strategies per iteration must reproduce the tree
    solver exactly.
    """
    import kuhn_cfr
    Base = kuhn_cfr.Node

    class FrozenNode(Base):
        frozen = None

        def strategy(self):
            return self.frozen if self.frozen is not None else Base.strategy(self)

    monkeypatch.setattr(kuhn_cfr, "Node", FrozenNode)
    week1 = KuhnCFR()
    for _, key in kuhn_tree.index:
        week1.get_node(key)
    solver = TabularCFR(kuhn_tree, "cfr", alternating=False)
    for _ in range(500):
        solver.step()
        for node in week1.nodes.values():
            node.frozen = None
            node.frozen = Base.strategy(node)
        for cards in kuhn_cfr.DEALS:
            week1.cfr(cards, "", [1.0, 1.0])
    assert exploitability(kuhn_tree, solver.average_policy()) == pytest.approx(
        kuhn_exploitability(week1.average_profile()), abs=1e-9)


@pytest.mark.parametrize("alpha", [0.0, 0.2, 1 / 3])
def test_kuhn_known_equilibrium_on_tree(kuhn_tree, alpha):
    eq = known_equilibrium(alpha)
    sigma = np.zeros(kuhn_tree.F)
    for (player, key), i in kuhn_tree.index.items():
        o = kuhn_tree.info_offset[i]
        sigma[o:o + 2] = eq[key]
    assert exploitability(kuhn_tree, sigma) == pytest.approx(0.0, abs=1e-12)
    assert expected_value(kuhn_tree, sigma) == pytest.approx(-1 / 18, abs=1e-12)


# --- cross-validation against OpenSpiel (skipped if not installed) -------------
def test_matches_openspiel_on_leduc(leduc_tree):
    pyspiel = pytest.importorskip("pyspiel")
    from open_spiel.python import policy as os_policy
    from open_spiel.python.algorithms import cfr as os_cfr
    from open_spiel.python.algorithms import exploitability as os_expl

    game = pyspiel.load_game("leduc_poker")
    assert exploitability(leduc_tree, uniform_policy(leduc_tree)) == pytest.approx(
        os_expl.exploitability(game, os_policy.UniformRandomPolicy(game)), abs=1e-9)

    ref, mine = os_cfr.CFRSolver(game), TabularCFR(leduc_tree, "cfr", alternating=True)
    for _ in range(50):
        ref.evaluate_and_update_policy()
        mine.step()
    assert exploitability(leduc_tree, mine.average_policy()) == pytest.approx(
        os_expl.exploitability(game, ref.average_policy()), abs=1e-9)


# --- solver behaviour -----------------------------------------------------------
def test_variant_ranking_on_leduc(leduc_tree):
    eps = {}
    for name, kw in {"sim": dict(variant="cfr", alternating=False),
                     "alt": dict(variant="cfr", alternating=True),
                     "cfr+": dict(variant="cfr+"),
                     "dcfr": dict(variant="dcfr", alternating=True)}.items():
        s = TabularCFR(leduc_tree, **kw)
        for _ in range(300):
            s.step()
        eps[name] = exploitability(leduc_tree, s.average_policy())
    assert eps["cfr+"] < eps["alt"] < eps["sim"]
    assert eps["dcfr"] < eps["alt"]


def test_cfr_plus_reaches_known_leduc_value(leduc_tree):
    s = TabularCFR(leduc_tree, "cfr+")
    for _ in range(2000):
        s.step()
    pol = s.average_policy()
    assert exploitability(leduc_tree, pol) < 1e-3
    assert expected_value(leduc_tree, pol) == pytest.approx(-0.0856, abs=2e-4)


def test_mccfr_converges_on_kuhn(kuhn_tree):
    m = ExternalSamplingMCCFR(Kuhn(), seed=3)
    for _ in range(30_000):
        m.step()
    assert exploitability(kuhn_tree, m.average_policy(kuhn_tree)) < 0.02


def test_mccfr_is_deterministic_given_seed(kuhn_tree):
    runs = []
    for _ in range(2):
        m = ExternalSamplingMCCFR(Kuhn(), seed=7)
        for _ in range(500):
            m.step()
        runs.append(m.average_policy(kuhn_tree))
    assert np.allclose(runs[0], runs[1])
