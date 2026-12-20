"""Restricted Hold'em tests: evaluator, abstraction, betting tree, card-level engine, CFR, agent."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from holdem_abstraction import (_draw_distinct, assign_buckets, bucket_edges, make_pool,        # noqa: E402
                                preflop_class, preflop_class_table)
from holdem_agents import baseline_tables                                      # noqa: E402
from holdem_cfr import (BettingTree, Deals, HoldemCFR, best_response_value,    # noqa: E402
                        cross_fit_exploitability, exact_value, exploitability,
                        payoff_vector, uniform_table)
from holdem_eval import category, evaluate7                                    # noqa: E402
from holdem_game import play_hand                                              # noqa: E402

B = 10


def random_hands(n, seed=0):
    return np.argsort(np.random.default_rng(seed).random((n, 52)), axis=1)[:, :7]


# --- evaluator --------------------------------------------------------------------
def test_evaluator_matches_treys_ordering():
    treys = pytest.importorskip("treys")
    ev = treys.Evaluator()
    rk, su = "23456789TJQKA", "cdhs"
    card = lambda c: treys.Card.new(rk[c // 4] + su[c % 4])
    h = random_hands(6000, seed=1)
    mine = evaluate7(h)
    lib = np.array([ev.evaluate([card(c) for c in r[:2]], [card(c) for c in r[2:]]) for r in h])
    assert np.all(np.sign(mine[1:] - mine[:-1]) == np.sign(lib[:-1] - lib[1:]))        # same ordering
    pairs = {(int(a), int(b)) for a, b in zip(mine, lib)}                                # same tie classes
    assert len(pairs) == len(set(mine.tolist())) == len(set(lib.tolist()))


def test_evaluator_category_frequencies():
    freq = np.bincount(category(evaluate7(random_hands(200_000, seed=2))), minlength=9) / 200_000
    known = [0.17412, 0.43822, 0.23496, 0.04830, 0.04619, 0.03025, 0.02596, 0.00168, 0.00031]
    assert np.allclose(freq[:8], known[:8], atol=0.004)
    assert 0.0001 < freq[8] < 0.0006


def test_evaluator_is_safe_for_int8_input():
    """Regression: int8 input used to overflow the rank bit-shifts and corrupt straights/flushes."""
    h = random_hands(20_000, seed=3)
    assert np.array_equal(evaluate7(h.astype(np.int8)), evaluate7(h.astype(np.int64)))


def test_known_hands_rank_correctly():
    card = lambda s: "23456789TJQKA".index(s[0]) * 4 + "cdhs".index(s[1])
    hand = lambda *names: [card(n) for n in names]
    ladder = [hand("2c", "7d", "9h", "Js", "Qc", "3d", "4d"),      # high card
              hand("2c", "2d", "9h", "Js", "Qc", "3d", "5d"),      # pair
              hand("2c", "2d", "9h", "9s", "Qc", "3d", "5d"),      # two pair
              hand("2c", "2d", "2h", "9s", "Qc", "3d", "5s"),      # trips
              hand("Ac", "2d", "3h", "4s", "5c", "9d", "Kd"),      # wheel straight
              hand("2c", "4c", "6c", "8c", "Tc", "Qd", "Kd"),      # flush
              hand("2c", "2d", "2h", "9s", "9c", "3d", "5s"),      # full house
              hand("9c", "9d", "9h", "9s", "Kc", "Kd", "Kh"),      # quads
              hand("Ac", "2c", "3c", "4c", "5c", "9d", "Kd")]      # steel wheel
    scores = evaluate7(np.array(ladder))
    assert np.all(np.diff(scores) > 0)
    assert category(scores).tolist() == list(range(9))


# --- abstraction ---------------------------------------------------------------------
def test_preflop_classes_cover_all_1326_hands():
    combos = np.array(list(itertools.combinations(range(52), 2)), dtype=np.int8)   # int8 on purpose
    counts = np.bincount(preflop_class(combos), minlength=169)
    assert set(counts[:13]) == {6} and set(counts[13:91]) == {4} and set(counts[91:]) == {12}


def test_preflop_equity_table_matches_known_values():
    eq = preflop_class_table(6000, np.random.default_rng(0))
    aces, deuces, seven_two = eq[12], eq[0], eq[91 + 6 * 5 // 2 + 0]
    assert aces == pytest.approx(0.852, abs=0.02)
    assert deuces == pytest.approx(0.503, abs=0.02)
    assert seven_two == pytest.approx(0.346, abs=0.02)
    weights = np.array([6] * 13 + [4] * 78 + [12] * 78)
    assert (eq * weights).sum() / weights.sum() == pytest.approx(0.5, abs=0.01)


def test_draw_distinct_redraws_when_all_rows_invalid():
    class FakeRNG:
        def __init__(self):
            self.calls = 0
        def integers(self, low, high, size):
            self.calls += 1
            assert self.calls <= 2, "invalid rows were not redrawn"
            return np.array([[0, 0]] if self.calls == 1 else [[1, 2]])
    assert _draw_distinct(np.array([[0]], dtype=np.int8), 2, FakeRNG()).tolist() == [[1, 2]]


# --- betting tree ------------------------------------------------------------------------
def test_betting_tree_structure():
    tree = BettingTree()
    assert tree.n_dec == 160
    assert np.bincount([n.street for n in tree.dec]).tolist() == [4, 12, 36, 108]
    leaves = {"fold": 0, "show": 0}

    def walk(n):
        if n.kind != "dec":
            leaves[n.kind] += 1
        for c in n.children:
            walk(c)
    walk(tree.root)
    assert leaves == {"fold": 81, "show": 81}


@pytest.fixture(scope="module")
def tiny():
    """A small real pool (300 deals) with buckets, plus the tree and baseline tables."""
    rng = np.random.default_rng(0)
    class_eq = preflop_class_table(600, rng)
    pool = make_pool(300, rng, class_eq, rollouts=30)
    edges = bucket_edges(pool, B)
    tree = BettingTree()
    deals = Deals(assign_buckets(pool, edges), pool["outcome"], B)
    return tree, pool, deals, baseline_tables(tree, B)


def test_card_engine_agrees_with_vector_evaluation_deal_by_deal(tiny):
    """play_hand implements the rules independently of BettingTree; deterministic matchups must match exactly."""
    tree, pool, deals, tabs = tiny
    for a, b in (("Always-Call", "Always-Raise"), ("TAG", "Always-Call"), ("Always-Raise", "TAG"), ("TAG", "TAG")):
        vec = payoff_vector(tree, (tabs[a], tabs[b]), deals)
        for i in range(deals.n):
            def choose(p, street, hist, legal, i=i):
                node = tree.by_key[f"{street}:{hist}"]
                row = (tabs[a] if p == 0 else tabs[b])[node.idx, deals.bk[p][street][i]]
                return int(np.argmax(row))
            assert play_hand(pool["cards"][i], choose) == vec[i], (a, b, i)


def test_matchup_values_are_zero_sum_and_antisymmetric(tiny):
    tree, _, deals, tabs = tiny
    names = list(tabs)
    for a in names:
        assert exact_value(tree, tabs[a], tabs[a], deals) == pytest.approx(0.0, abs=1e-9)
        for b in names:
            assert exact_value(tree, tabs[a], tabs[b], deals) == pytest.approx(
                -exact_value(tree, tabs[b], tabs[a], deals), abs=1e-9)


def test_greedy_response_table_reproduces_response_value(tiny):
    tree, _, deals, tabs = tiny
    tab = tabs["TAG"]
    values = []
    for br in (0, 1):
        value, table = best_response_value(tree, tab, br, deals, return_table=True)
        again = (payoff_vector(tree, (table, tab), deals).mean() if br == 0
                 else -payoff_vector(tree, (tab, table), deals).mean())
        assert value == pytest.approx(again, abs=1e-9)
        values.append(value)
    assert sum(values) >= 0                              # sanity check on this fixture, not a theorem


def test_cfr_reduces_response_proxy_on_fixture(tiny):
    tree, _, deals, _ = tiny
    solver = HoldemCFR(tree, deals, "dcfr")
    start = exploitability(tree, uniform_table(tree, B), deals)
    for _ in range(40):
        solver.step()
    trained = exploitability(tree, solver.average(), deals)
    assert trained < start / 5
    half = np.arange(deals.n) % 2 == 0
    a, b = deals.subset(np.nonzero(half)[0]), deals.subset(np.nonzero(~half)[0])
    assert np.isfinite(cross_fit_exploitability(tree, solver.average(), a, b))


# --- the trained agent (uses saved results) ---------------------------------------------
needs_results = pytest.mark.skipif(not (ROOT / "results" / "holdem" / "dcfr.npy").exists(),
                                   reason="run src/run_holdem.py first")


@needs_results
def test_agent_returns_valid_legal_distributions_and_sensible_play():
    from holdem_agent import HoldemAgent
    agent = HoldemAgent.load(seed=0)
    aces = [12 * 4, 12 * 4 + 1]
    probs = agent.action_probs(aces, [], "")
    assert sum(probs.values()) == pytest.approx(1.0) and set(probs) == {0, 1, 2}
    assert probs[2] > 0.95                                         # small blind raises pocket aces
    seven_two = [5 * 4, 0 * 4 + 1]
    assert agent.action_probs(seven_two, [], "")[0] > 0.95         # and folds 72 offsuit
    probs = agent.action_probs(aces, [12 * 4 + 2, 8, 13], "ck/")   # big blind first to act on the flop
    assert set(probs) == {1, 2} and sum(probs.values()) == pytest.approx(1.0)
    assert agent.act(aces, [], "") in (0, 1, 2)


@needs_results
def test_exported_policy_round_trips():
    from holdem_agent import HoldemAgent
    agent = HoldemAgent.load()
    export = agent.export()
    assert len(export["nodes"]) == 160 and export["n_buckets"] == B
    node = export["nodes"]["1:ck/"]
    assert np.allclose(np.array(node["table"]), agent.table[agent.tree.by_key["1:ck/"].idx], atol=1e-5)
    assert np.allclose(np.sum(node["table"], axis=1), 1.0, atol=1e-4)
