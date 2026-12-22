"""Local best response to a live Week 5 policy. No training pool required."""
import argparse
import json

import numpy as np

from week6_paths import WEEK5, RUNS, PILOT
from holdem_abstraction import (BOARD_LEN, _draw_distinct, equity_mc, preflop_class,
                                sample_deals)
from holdem_agent import HoldemAgent
from holdem_eval import evaluate7


def particles(hole, board, count, rng):
    known = np.tile(np.r_[hole, board].astype(np.int8), (count, 1))
    draws = _draw_distinct(known, 7 - len(board), rng)
    return draws[:, :2], np.column_stack((known[:, 2:], draws[:, 2:]))


def distribution(agent, node, hands, board, rng):
    """Fresh bucketing noise per decision, as in HoldemAgent.action_probs."""
    if node.street == 0:
        eq = agent.class_eq[preflop_class(hands)]
    else:
        visible = np.tile(board[:BOARD_LEN[node.street]], (len(hands), 1))
        eq = equity_mc(hands, visible, agent.rollouts, rng)
    bins = np.searchsorted(agent.edges[node.street], eq, side="right")
    return agent.table[node.idx, bins]


def local_values(node, signs, weights, fold=None):
    """Net chips from the start of the hand. All passive continuations check down."""
    own, other = node.c[node.player], node.c[1 - node.player]
    values = {}
    if 0 in node.actions:
        values[0] = -own
    values[1] = other * float(weights @ signs)
    if 2 in node.actions:
        offer = node.children[node.actions.index(2)]
        stake = offer.c[node.player]
        values[2] = float(weights @ (fold * other + (1 - fold) * stake * signs))
    return values


def respond(agent, node, hole, board, observed, count, rng):
    # Only the responder's private cards, exposed board and public actions enter.
    opp, boards = particles(hole, board, count, rng)
    ours = evaluate7(np.column_stack((np.tile(hole, (count, 1)), boards)))
    theirs = evaluate7(np.column_stack((opp, boards)))
    signs = np.sign(ours - theirs).astype(float)
    w = np.ones(count)
    for previous, action in observed:
        w *= distribution(agent, previous, opp, board, rng)[:, action]
    fallback = not w.sum()
    if fallback:
        w.fill(1)
    w /= w.sum()
    fold = None
    if 2 in node.actions:
        reply = node.children[node.actions.index(2)]
        fold = distribution(agent, reply, opp, board, rng)[:, 0]
    scores = local_values(node, signs, w, fold)
    return max(scores, key=scores.get), fallback, float(1 / (w @ w))


def play(agent, deal, seat, count, rng, action_rng):
    node = agent.tree.root
    observed = []
    diagnostics = []
    while node.kind == "dec":
        p = node.player
        hole = deal[2*p:2*p+2].copy()
        board = deal[4:4+BOARD_LEN[node.street]].copy()
        if p == seat:
            action, fallback, ess = respond(agent, node, hole, board, observed, count, rng)
            diagnostics.append((fallback, ess))
        else:
            pi = agent.action_probs(hole, board, node.hist)
            probs = np.array(list(pi.values()))
            action = action_rng.choice(list(pi), p=probs / probs.sum())
            observed.append((node, action))
        node = node.children[node.actions.index(action)]
    if node.kind == "fold":
        chips = node.c[node.folder] * (-1 if seat == node.folder else 1)
    else:
        scores = evaluate7(np.array([np.r_[deal[:2], deal[4:]], np.r_[deal[2:4], deal[4:]]]))
        chips = int(np.sign(scores[seat] - scores[1-seat])) * node.c[0]
    return chips, diagnostics


def summarize(payoffs):
    if len(payoffs) < 2:
        raise ValueError("need at least two duplicate pairs")
    paired = np.mean(payoffs, axis=1)
    mean = float(paired.mean())
    se = float(paired.std(ddof=1) / np.sqrt(len(paired)))
    return dict(seat_chips=np.mean(payoffs, axis=0).tolist(), chips_per_hand=mean,
                se=se, bb_per_100=50*mean, ci95_bb_per_100=[50*(mean+d*1.96*se) for d in (-1, 1)])


def load_target(name, **kwargs):
    """Read the pilot, a local training run or an archived Week 5 table."""
    if not name or not name.replace("_", "").isalnum():
        raise ValueError("Use a policy name without a path or suffix")
    if name == "pilot":
        path = PILOT / "pilot.npy"
    elif name.startswith("deep_"):
        path = RUNS / (name + ".npy")
    else:
        path = WEEK5 / (name + ".npy")
    with np.load(WEEK5 / "abstraction.npz") as ab:
        table = np.load(path, allow_pickle=False)
        agent = HoldemAgent(table, ab["edges"], ab["class_eq"], **kwargs)
    if table.shape != (agent.tree.n_dec, agent.edges.shape[1] + 1, 3):
        raise ValueError("Policy and Week 5 abstraction dimensions disagree")
    return agent


def evaluate(name="dcfr", pairs=200, particles=128, rollouts=250, seed=91):
    if min(particles, rollouts) < 1 or pairs < 2:
        raise ValueError("need positive budgets and at least two pairs")
    deals, target, search, actions = np.random.SeedSequence(seed).spawn(4)
    agent = load_target(name, seed=target, rollouts=rollouts)
    rng, action_rng = np.random.default_rng(search), np.random.default_rng(actions)
    scores, diagnostics = [], []
    for deal in sample_deals(pairs, np.random.default_rng(deals)):
        row = []
        for seat in (0, 1):
            chips, stats = play(agent, deal, seat, particles, rng, action_rng)
            row.append(chips)
            diagnostics.extend(stats)
        scores.append(row)
    fallback, ess = np.array(diagnostics).T
    return dict(**summarize(scores), decisions=len(ess), prior_fallbacks=int(fallback.sum()),
                mean_ess=float(ess.mean()), pair_payoffs=scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="dcfr")
    for key, default in dict(pairs=200, particles=128, rollouts=250, seed=91).items():
        parser.add_argument("--" + key, type=int, default=default)
    config = vars(parser.parse_args())
    report = evaluate(**config)
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / "lbr_{name}_{seed}_{pairs}_{particles}_{rollouts}.json".format(**config)
    path.write_text(json.dumps(dict(config=config, **report), indent=2))
    report.pop("pair_payoffs")
    print(path, report)
