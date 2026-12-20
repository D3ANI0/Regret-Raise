"""Verify the shipped restricted Hold'em archive without training (NumPy only)."""
import itertools
import json
import numpy as np
from holdem_eval import evaluate7
from holdem_abstraction import _draw_distinct, preflop_class
from holdem_game import play_hand
from run_holdem import OUT, N_BUCKETS, BettingTree, agent_tables, load_deals, concat_deals
from holdem_cfr import payoff_vector, duplicate_scores, exact_value, exploitability, cross_fit_exploitability


def main():
    tree = BettingTree()
    assert tree.n_dec == 160
    assert np.bincount([n.street for n in tree.dec]).tolist() == [4, 12, 36, 108]
    tabs = agent_tables(tree)
    for name, tab in tabs.items():
        assert tab.shape == (160, 10, 3), name
        assert np.isfinite(tab).all() and np.all(tab >= 0), name
        assert np.allclose(tab.sum(axis=2), 1) and not np.any(tab * ~tree.mask[:, None, :]), name
    combos = np.array(list(itertools.combinations(range(52), 2)), dtype=np.int8)
    counts = np.bincount(preflop_class(combos), minlength=169)
    assert (counts == np.array([6]*13+[4]*78+[12]*78)).all()
    class FakeRNG:
        calls = 0
        def integers(self, low, high, size):
            self.calls += 1
            assert self.calls <= 2
            return np.array([[0, 0]] if self.calls == 1 else [[1, 2]])
    assert _draw_distinct(np.array([[0]], dtype=np.int8), 2, FakeRNG()).tolist() == [[1, 2]]
    for name in ("train", "test", "test2"):
        with np.load(OUT / f"pool_{name}.npz") as pool:
            cards = pool["cards"]
            assert cards.shape == (24000, 9)
            assert np.all((cards >= 0) & (cards < 52))
            assert np.all(np.diff(np.sort(cards, axis=1), axis=1) > 0)
            h0 = np.concatenate([cards[:, :2], cards[:, 4:]], axis=1)
            h1 = np.concatenate([cards[:, 2:4], cards[:, 4:]], axis=1)
            assert np.array_equal(np.sign(evaluate7(h0)-evaluate7(h1)), pool["outcome"])
            assert np.array_equal(evaluate7(h0), evaluate7(h0.astype(np.int64)))
    train, test, test2 = [load_deals(n) for n in ("train", "test", "test2")]
    both = concat_deals(test, test2)
    archive = json.loads((OUT / "tournament.json").read_text())
    assert archive["deals"] == both.n == 48000
    for a in tabs:
        for b in tabs:
            assert np.isclose(exact_value(tree, tabs[a], tabs[b], both), archive["matrix"][a][b], atol=1e-12, rtol=0)
    for m in archive["matches"]:
        x, y = duplicate_scores(tree, tabs[m["hero"]], tabs[m["villain"]], both)
        d = (x+y)/2
        ci = 1.96*d.std(ddof=1)/np.sqrt(len(d))
        var_reduction = 1-d.var(ddof=1)/(0.25*(x.var(ddof=1)+y.var(ddof=1)))
        for got, key in [(d.mean(),"chips"),(d.mean()*50,"bb100"),(ci,"ci95_chips"),(ci*50,"ci95_bb100"),(var_reduction,"variance_reduction")]:
            assert np.isclose(got, m[key], atol=1e-12, rtol=0)
    for name, e in archive["exploitability"].items():
        t = tabs[name]
        actual = [exploitability(tree,t,train),exploitability(tree,t,both),cross_fit_exploitability(tree,t,test,test2),cross_fit_exploitability(tree,t,test2,test)]
        assert np.allclose(actual, [e["train_in_sample"],e["heldout_in_sample"],*e["cross_fit"]], atol=1e-12, rtol=0)
    with np.load(OUT / "pool_test.npz") as pool:
        indices = np.arange(300)
        small = test.subset(indices)
        for a,b in [("Always-Call","Always-Raise"),("TAG","Always-Call"),("Always-Raise","TAG"),("TAG","TAG")]:
            target = payoff_vector(tree, (tabs[a],tabs[b]), small)
            for i in indices:
                def choose(p,s,h,legal):
                    n=tree.by_key[f"{s}:{h}"]
                    return int(np.argmax(tabs[(a,b)[p]][n.idx,small.bk[p][s][i]]))
                assert play_hand(pool["cards"][i],choose)==target[i]
    print("Verified: 3 pools (72,000 deals), 7 legal policy tables, 49 payoff cells, 16 paired matchups, 12 response scores, 1,200 independent card-engine comparisons.")


if __name__ == "__main__":
    main()
