"""Verify the archived Python evaluation, including within-deal differences."""
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from holdem_cfr import BettingTree

def estimate(sample):
    center = mean(sample) * 50
    error = 50 * stdev(sample) / sqrt(len(sample))
    return dict(pairs=len(sample), bb_per_100=center, se=error,
                ci95=[center - 1.96*error, center + 1.96*error])

def verify(folder):
    table = np.load(folder / "deep_1.npy", allow_pickle=False)
    tree = BettingTree()
    assert table.shape == (tree.n_dec, 10, 3)
    assert np.isfinite(table).all() and (table >= 0).all()
    assert np.allclose(table.sum(axis=2), 1., rtol=0, atol=1e-12)
    assert not table[~np.broadcast_to(tree.mask[:, None, :], table.shape)].any()
    log = json.loads((folder / "deep_1.json").read_text())
    assert len(log["training"]) == 60 and log["config"]["seed"] == 1
    scores = {}
    for name in ("deep_1", "dcfr", "pilot"):
        scores[name] = []
        for seed in (93, 94):
            obj = json.loads((folder / f"lbr_{name}_{seed}_1024_24_12.json").read_text())
            assert obj["config"] == dict(name=name, pairs=1024, particles=24,
                                         rollouts=12, seed=seed)
            matrix = np.array(obj["pair_payoffs"], dtype=float)
            assert matrix.shape == (1024, 2) and np.max(np.abs(matrix)) <= 14
            assert np.allclose(matrix.mean(axis=0), obj["seat_chips"])
            pairs = matrix.mean(axis=1).tolist()
            stats = estimate(pairs)
            assert isclose(stats["bb_per_100"], obj["bb_per_100"], abs_tol=1e-12)
            assert np.allclose(stats["ci95"], obj["ci95_bb_per_100"], atol=1e-10, rtol=0)
            scores[name].extend(pairs)
    scores["deep_1_minus_dcfr"] = [a-b for a,b in zip(scores["deep_1"],scores["dcfr"])]
    scores["pilot_minus_dcfr"] = [a-b for a,b in zip(scores["pilot"],scores["dcfr"])]
    return {name: estimate(values) for name,values in scores.items()}

if __name__ == "__main__":
    print(json.dumps(verify(HERE), indent=2))
