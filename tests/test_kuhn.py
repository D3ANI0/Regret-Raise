"""Sanity tests for Week 1. Run from the repo root:  pytest"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pytest

from kuhn_cfr import (KuhnCFR, exploitability, expected_value,
                      known_equilibrium, loglog_slope)

GAME_VALUE = -1 / 18


@pytest.mark.parametrize("alpha", [0.0, 1 / 6, 1 / 3])
def test_known_equilibrium_has_zero_exploitability(alpha):
    eq = known_equilibrium(alpha)
    assert exploitability(eq) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("alpha", [0.0, 1 / 6, 1 / 3])
def test_known_equilibrium_value(alpha):
    assert expected_value(known_equilibrium(alpha)) == pytest.approx(GAME_VALUE, abs=1e-12)


def test_always_bet_is_exploitable():
    always_bet = {k: np.array([0.0, 1.0]) for k in known_equilibrium(0.0)}
    assert exploitability(always_bet) > 0.1


def test_cfr_converges_to_equilibrium():
    solver = KuhnCFR()
    solver.train(20_000, log_points=[])
    profile = solver.average_profile()
    assert exploitability(profile) < 0.005
    assert expected_value(profile) == pytest.approx(GAME_VALUE, abs=5e-3)
    # structure from Appendix B
    a = profile["J"][1]
    assert 0.0 <= a <= 1 / 3 + 0.01
    assert profile["K"][1] == pytest.approx(3 * a, abs=0.03)
    assert profile["Jp"][1] == pytest.approx(1 / 3, abs=0.03)
    assert profile["Qb"][1] == pytest.approx(1 / 3, abs=0.03)


def test_average_strategy_converges_at_least_sqrt_rate_but_last_iterate_does_not():
    solver = KuhnCFR()
    history = solver.train(20_000)
    ts, eps_avg, eps_last = (np.array(x) for x in zip(*history))
    assert loglog_slope(ts, eps_avg) < -0.4      # ~O(T^-1/2) or faster
    assert loglog_slope(ts, eps_last) > -0.2     # last iterate does not converge
