"""Week 4 tests: bots, duplicate-deal arena, exact matchup values."""
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from arena import duplicate_match, exact_match_value, play_hand         # noqa: E402
from baselines import (PolicyAgent, baseline_policies, parse_key,        # noqa: E402
                       rule_tag)
from cfr import TabularCFR                                              # noqa: E402
from games import FOLD, CALL, RAISE, Leduc                              # noqa: E402
from tree import build_tree                                             # noqa: E402

ALL = (FOLD, CALL, RAISE)


@pytest.fixture(scope="module")
def setup():
    game = Leduc()
    tree = build_tree(game)
    bots = baseline_policies(tree)
    solver = TabularCFR(tree, "cfr+")
    for _ in range(1000):
        solver.step()
    agents = dict(bots, **{"CFR+": solver.average_policy()})
    return game, tree, agents


def test_parse_key():
    assert parse_key("J:") == (0, None, 0, False)
    assert parse_key("K:cr") == (2, None, 0, True)
    assert parse_key("Q:cc/Kr") == (1, 2, 1, True)
    assert parse_key("Q:cr/Kc") == (1, 2, 1, False)       # facing nothing: the raise was in round 1


def test_tag_rules_on_hand_checked_spots():
    assert rule_tag("K:", (CALL, RAISE)) == RAISE          # King opens with a bet
    assert rule_tag("J:", (CALL, RAISE)) == CALL           # Jack checks
    assert rule_tag("J:r", ALL) == FOLD                    # Jack folds to a bet
    assert rule_tag("Q:cc/Kr", ALL) == CALL                # Queen only calls in round 2
    assert rule_tag("J:cc/Jr", ALL) == RAISE               # Jack pairs the board
    assert rule_tag("K:cc/Qrr", (FOLD, CALL)) == CALL      # raise cap reached: cannot raise


def test_every_policy_is_a_proper_distribution(setup):
    _, tree, agents = setup
    for name, pol in agents.items():
        assert np.allclose(np.add.reduceat(pol, tree.info_offset), 1.0), name
        assert (pol >= 0).all()


def test_forced_showdowns():
    game = Leduc()
    from baselines import PolicyAgent as PA, policy_from_rule, rule_always_call
    tree = build_tree(game)
    call = PA(tree, policy_from_rule(tree, rule_always_call))
    rng = random.Random(0)
    # seat 0 holds J, seat 1 holds K, board Q: check-check both rounds, King wins 1 chip
    assert play_hand(game, (call, call), (0, 4, 2), rng) == -1
    # same hands, board J (card 1): seat 0 pairs the board and wins
    assert play_hand(game, (call, call), (0, 4, 1), rng) == 1


def test_exact_values_are_antisymmetric_and_selfplay_is_zero(setup):
    _, tree, agents = setup
    names = list(agents)
    for a in names:
        assert exact_match_value(tree, agents[a], agents[a]) == pytest.approx(0.0, abs=1e-12)
        for b in names:
            assert exact_match_value(tree, agents[a], agents[b]) == pytest.approx(
                -exact_match_value(tree, agents[b], agents[a]), abs=1e-12)


def test_equilibrium_beats_every_bot_exactly(setup):
    _, tree, agents = setup
    for bot in ("Random", "Always-Call", "Always-Raise", "TAG"):
        assert exact_match_value(tree, agents["CFR+"], agents[bot]) > 0.1


@pytest.mark.parametrize("hero,villain", [("TAG", "Random"), ("CFR+", "TAG")])
def test_sampled_duplicate_match_agrees_with_exact_value(setup, hero, villain):
    game, tree, agents = setup
    r = duplicate_match(game, PolicyAgent(tree, agents[hero]), PolicyAgent(tree, agents[villain]),
                        num_deals=20_000, seed=5)
    exact = exact_match_value(tree, agents[hero], agents[villain])
    assert abs(r["mean"] - exact) < 2.1 * r["ci95"]        # about 4 standard errors


def test_duplicate_deals_reduce_variance(setup):
    game, tree, agents = setup
    r = duplicate_match(game, PolicyAgent(tree, agents["TAG"]), PolicyAgent(tree, agents["Always-Call"]),
                        num_deals=10_000, seed=2)
    assert r["corr_XY"] < -0.2 and r["variance_reduction"] > 0.2


# --- Regression tests for input validation and reproducibility ----------------
def test_multi_digit_seed_and_policy_validation(setup, tmp_path):
    from run_week4 import load_deep_policies

    _, tree, agents = setup
    np.save(tmp_path / "deepcfr_s12.npy", agents["Random"])
    np.save(tmp_path / "deepcfr_s2.npy", agents["Random"])
    assert list(load_deep_policies(tree, tmp_path)) == [
        "Deep CFR (seed 2)", "Deep CFR (seed 12)"
    ]

    np.save(tmp_path / "deepcfr_s13.npy", np.zeros(tree.F))
    with pytest.raises(ValueError, match="sum to one"):
        load_deep_policies(tree, tmp_path)


def test_missing_deep_policies(setup, tmp_path):
    from run_week4 import load_deep_policies

    _, tree, _ = setup
    with pytest.raises(ValueError, match="No Deep CFR policies"):
        load_deep_policies(tree, tmp_path)


def test_invalid_policy_is_rejected(setup):
    _, tree, _ = setup
    with pytest.raises(ValueError, match="shape"):
        PolicyAgent(tree, np.zeros(tree.F + 1))
    bad = np.ones(tree.F)
    bad[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        PolicyAgent(tree, bad)


def test_duplicate_match_needs_two_pairs(setup):
    game, tree, agents = setup
    agent = PolicyAgent(tree, agents["Random"])
    with pytest.raises(ValueError, match="At least two"):
        duplicate_match(game, agent, agent, num_deals=1)


def test_degenerate_payoff_statistics(monkeypatch):
    import arena

    monkeypatch.setattr(arena, "play_hand", lambda *args: 0)
    result = duplicate_match(Leduc(), None, None, num_deals=3)
    assert result["mean"] == result["ci95"] == 0.0
    assert result["variance_reduction"] is None
    assert result["corr_XY"] is None


def test_duplicate_match_reproducibility(setup):
    game, tree, agents = setup
    hero = PolicyAgent(tree, agents["Random"])
    villain = PolicyAgent(tree, agents["TAG"])
    assert duplicate_match(game, hero, villain, num_deals=100, seed=9) == (
        duplicate_match(game, hero, villain, num_deals=100, seed=9)
    )
