"""Week 3 tests: Deep CFR components."""
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from deepcfr import (Config, DeepCFR, OracleDeepCFR, Reservoir, build_tables,   # noqa: E402
                     make_net, regret_matching_table, softmax_table,
                     table_to_flat, train_net)
from games import Kuhn, Leduc                                                   # noqa: E402
from tree import build_tree, exploitability, uniform_policy                     # noqa: E402


@pytest.fixture(scope="module")
def kuhn():
    g = Kuhn()
    return g, build_tree(g)


@pytest.fixture(scope="module")
def leduc():
    g = Leduc()
    return g, build_tree(g)


def test_reservoir_keeps_every_item_with_probability_M_over_N():
    """Eq. (22): after N items, each is in the buffer with probability M/N."""
    M, N, trials = 10, 50, 3000
    hits = np.zeros(N)
    for s in range(trials):
        r = Reservoir(M, 1, random.Random(s))
        for j in range(N):
            r.add(j, 1, np.zeros(1, dtype=np.float32))
        hits[r.info[:r.size]] += 1
    freq = hits / trials
    assert np.allclose(freq, M / N, atol=0.04)
    assert r.size == M and r.seen == N


@pytest.mark.parametrize("fixture", ["kuhn", "leduc"])
def test_every_infoset_gets_a_distinct_feature_vector(fixture, request):
    g, tree = request.getfixturevalue(fixture)
    X, M, _ = build_tables(tree, g.name)
    assert len({tuple(r.tolist()) for r in X}) == tree.n_infosets
    assert (M.sum(1) >= 1).all()


def test_regret_matching_table_masks_and_normalises(leduc):
    g, tree = leduc
    X, M, _ = build_tables(tree, g.name)

    class Fixed(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros(x.shape[0], 3)
            out[:, 0], out[:, 1], out[:, 2] = -1.0, 2.0, 6.0   # fold illegal in some infosets
            return out

    tab = regret_matching_table(Fixed(), X, M)
    assert np.allclose(tab.sum(1), 1.0)
    assert (tab[M.numpy() == 0] == 0).all()
    both = (M[:, 1] == 1) & (M[:, 2] == 1)                  # call and raise both legal
    assert np.allclose(tab[both, 1], 0.25) and np.allclose(tab[both, 2], 0.75)
    only_call = (M[:, 1] == 1) & (M[:, 2] == 0)             # raise cap reached
    assert only_call.any() and np.allclose(tab[only_call, 1], 1.0)

    class AllNegative(torch.nn.Module):
        def forward(self, x):
            return -torch.ones(x.shape[0], 3)

    tab = regret_matching_table(AllNegative(), X, M)
    assert np.allclose(tab, (M / M.sum(1, keepdim=True)).numpy())   # uniform over legal moves


def test_uniform_table_maps_to_uniform_policy(leduc):
    g, tree = leduc
    X, M, flat_action = build_tables(tree, g.name)
    tab = (M / M.sum(1, keepdim=True)).numpy()
    assert np.allclose(table_to_flat(tab, tree, flat_action), uniform_policy(tree))


def test_train_net_fits_stored_targets(kuhn):
    g, tree = kuhn
    X, M, _ = build_tables(tree, g.name)
    cfg = Config(hidden=32)
    rng = np.random.default_rng(0)
    target_table = rng.normal(size=(tree.n_infosets, 2)).astype(np.float32) * M.numpy()
    buf = Reservoir(5000, 2, random.Random(0))
    for _ in range(5000):
        i = int(rng.integers(tree.n_infosets))
        buf.add(i, 1, target_table[i])
    net = make_net(X.shape[1], 2, cfg)
    train_net(net, buf, X, M, steps=800, batch=256, lr=3e-3, mode="adv",
              gen=torch.Generator().manual_seed(0))
    err = ((net(X).detach().numpy() - target_table) ** 2 * M.numpy()).sum(1).mean()
    assert err < 1e-2


def test_deep_cfr_learns_kuhn(kuhn):
    g, tree = kuhn
    cfg = Config(iterations=25, traversals=300, warm_start=True, adv_steps=150,
                 strat_steps=800, hidden=32)
    d = DeepCFR(g, tree, cfg, seed=0)
    for _ in range(cfg.iterations):
        d.step()
    expl, _ = d.evaluate()
    assert expl < 0.15 < exploitability(tree, uniform_policy(tree))   # uniform is 0.458


def test_oracle_deep_cfr_converges_on_kuhn(kuhn):
    g, tree = kuhn
    d = OracleDeepCFR(g, tree, Config(traversals=300), seed=0)
    for _ in range(80):
        d.step()
    assert d.evaluate()[0] < 0.05
