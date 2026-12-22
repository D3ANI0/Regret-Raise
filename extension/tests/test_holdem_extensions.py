from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from holdem_lbr import local_values, particles, summarize, evaluate, load_target
from holdem_cfr import BettingTree


def test_blockers_and_board():
    h, b = particles([50, 51], [0, 1, 2], 100, np.random.default_rng(7))
    assert np.all(b[:, :3] == [0, 1, 2])
    assert all(len(set([50, 51, *x, *y])) == 9 for x, y in zip(h, b))


def test_fold_correlation_and_stakes():
    tree = BettingTree()
    node = tree.by_key["2:rc/kk/"]
    scores = local_values(node, np.array([-1., 1.]), np.array([.5, .5]),
                          np.array([.75, 0.]))
    assert scores == {1: 0, 2: 4.5}
    assert local_values(tree.by_key["0:r"], np.array([-1.]), np.ones(1)) == {0: -2, 1: -4}


def test_duplicate_pair_units():
    report = summarize([[1, -1], [3, 1]])
    assert report["bb_per_100"] == 50
    assert report["se"] == pytest.approx(1)
    assert summarize([[4, -4], [-4, 4]])["se"] == 0


def test_live_seed():
    result = evaluate(pairs=3, particles=5, rollouts=4)
    assert result == evaluate(pairs=3, particles=5, rollouts=4)
    assert abs(result["chips_per_hand"]) <= 14


def test_neural_table():
    pytest.importorskip("torch")
    from holdem_deep import train, features
    tree = BettingTree()
    x, mask = features(tree, 2)
    assert x.shape == (tree.n_dec * 2, tree.n_dec + 10)
    cards = np.zeros((2, 2, 4), dtype=int)
    cards[1] = 1
    args = (cards, [-1, 1], 2, 2, 4, 3, 100, 8)
    table, net, report = train(*args)
    assert np.allclose(table.sum(2), 1)
    assert np.all(table >= 0)
    assert not table.reshape(-1, 3)[mask.numpy() == 0].any()
    assert report["samples"] > 0
    assert np.allclose(train(*args)[0], table)


def test_pilot_table_and_paths():
    agent = load_target("pilot", seed=1)
    assert agent.table.shape == (160, 10, 3)
    assert np.allclose(agent.table.sum(axis=2), 1)
    assert np.all(agent.table >= 0)
    assert not np.any(agent.table[~np.broadcast_to(agent.tree.mask[:, None, :], agent.table.shape)])
    with pytest.raises(ValueError):
        load_target("../dcfr")
