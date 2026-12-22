"""Deep CFR on the Week 5 pool. Run from the repository root."""
import argparse
import json
import random

import numpy as np
import torch

from week6_paths import WEEK5, RUNS
from deepcfr import MLP, Reservoir, regret_matching_table, softmax_table, train_net
from holdem_abstraction import assign_buckets
from holdem_cfr import BettingTree


def features(tree, bins):
    # Public history is unique to each decision node. No earlier private buckets.
    public = np.column_stack((np.eye(tree.n_dec), np.eye(4)[[n.street for n in tree.dec]],
                              tree.player, np.array([n.c for n in tree.dec]) / 14))
    x = np.column_stack((np.repeat(public, bins, axis=0),
                         np.tile(np.eye(bins), (tree.n_dec, 1)),
                         np.tile(np.linspace(0, 1, bins), tree.n_dec)))
    return (torch.tensor(x, dtype=torch.float32),
            torch.tensor(np.repeat(tree.mask, bins, axis=0), dtype=torch.float32))


def traverse(node, seat, cards, result, bins, sigma, adv, avg, t, rng):
    if node.kind == "fold":
        return node.c[node.folder] * (-1 if node.folder == seat else 1)
    if node.kind == "show":
        return int(result) * (1 - 2 * seat) * node.c[0]
    key = node.idx * bins + int(cards[node.player, node.street])
    pi = sigma[key]

    def visit(child):
        return traverse(child, seat, cards, result, bins, sigma, adv, avg, t, rng)

    if node.player != seat:
        avg.add(key, t, pi)
        return visit(rng.choices(node.children, weights=[pi[a] for a in node.actions])[0])
    values = np.zeros(3)
    for a, child in zip(node.actions, node.children):
        values[a] = visit(child)
    v = float(pi @ values)
    delta = np.zeros(3)
    for a in node.actions:
        delta[a] = (values[a] - v) / 14
    adv.add(key, t, delta)
    return v


def train(buckets, outcomes, bins, iterations=30, traversals=500, steps=300,
          capacity=200000, seed=0):
    if min(iterations, traversals, steps, capacity, len(outcomes)) < 1:
        raise ValueError("positive training budgets required")
    tree = BettingTree()
    x, mask = features(tree, bins)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    adv0, adv1, avg = [Reservoir(capacity, 3, random.Random(seed + i + 1))
                       for i in range(3)]
    sigma = (mask / mask.sum(1, keepdim=True)).numpy()
    log = []

    def fit(memory, mode, count):
        model = MLP(x.shape[1], 3, hidden=128)
        loss = train_net(model, memory, x, mask, count, 256, 0.001, mode, gen)
        return model, loss

    for t in range(1, iterations + 1):
        for p, memory in enumerate((adv0, adv1)):
            for _ in range(traversals):
                i = rng.randrange(len(outcomes))
                traverse(tree.root, p, buckets[i], outcomes[i], bins, sigma,
                         memory, avg, t, rng)
            model, loss = fit(memory, "adv", steps)
            rows = np.repeat(tree.player == p, bins)
            sigma[rows] = regret_matching_table(model, x, mask)[rows]
            log.append(dict(iteration=t, seat=p, last_loss=loss, seen=memory.seen))
    policy, loss = fit(avg, "strat", steps * 3)
    table = softmax_table(policy, x, mask).astype(float).reshape(tree.n_dec, bins, 3)
    table /= table.sum(2, keepdims=True)
    if not np.isfinite(table).all():
        raise ArithmeticError("nonfinite strategy")
    return table, policy, dict(training=log, strategy_loss=loss, samples=avg.seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in dict(iterations=30, traversals=500, steps=300,
                              capacity=200000, seed=0).items():
        parser.add_argument("--" + name, type=int, default=default)
    config = vars(parser.parse_args())
    with np.load(WEEK5 / "abstraction.npz") as ab, np.load(WEEK5 / "pool_train.npz") as pool:
        edges = ab["edges"]
        table, model, report = train(assign_buckets(pool, edges), pool["outcome"],
                                     edges.shape[1] + 1, **config)
    RUNS.mkdir(parents=True, exist_ok=True)
    stem = RUNS / ("deep_" + str(config["seed"]))
    np.save(stem.with_suffix(".npy"), table)
    torch.save(model.state_dict(), stem.with_suffix(".pt"))
    stem.with_suffix(".json").write_text(json.dumps(dict(config=config, **report), indent=2))
    print(stem, report["strategy_loss"])
