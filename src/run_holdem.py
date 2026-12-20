"""
Restricted Hold'em experiments.

  python src/run_holdem.py pool train 24000        # training pool + abstraction (cut points)   ~2 min
  python src/run_holdem.py pool test 24000         # held-out pool                              ~2 min
  python src/run_holdem.py train dcfr 600          # name in: cfr cfr+ lcfr dcfr; -> results/holdem/<name>.npy + log
  python src/run_holdem.py tournament              # duplicate-deal matches on the held-out pool
  python src/run_holdem.py plot
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from holdem_abstraction import (assign_buckets, bucket_edges, make_pool,        # noqa: E402
                                preflop_class_table)
from holdem_agents import baseline_tables                                      # noqa: E402
from holdem_abstraction import sample_deals                                    # noqa: E402
from holdem_game import TableAgent, play_with_agents                           # noqa: E402
from holdem_cfr import (BettingTree, Deals, HoldemCFR, cross_fit_exploitability,  # noqa: E402
                        duplicate_scores, exact_value, exploitability, uniform_table)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "holdem"
N_BUCKETS = 10


def load_deals(name):
    abstraction = np.load(OUT / "abstraction.npz")
    pool = dict(np.load(OUT / f"pool_{name}.npz"))
    return Deals(assign_buckets(pool, abstraction["edges"]), pool["outcome"], N_BUCKETS)


def cmd_pool(name, n):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if name == "train":
        rng = np.random.default_rng(100)
        class_eq = preflop_class_table(20000, rng)
    else:
        class_eq = np.load(OUT / "abstraction.npz")["class_eq"]
        rng = np.random.default_rng({"test": 200, "test2": 300}[name])
    pool = make_pool(n, rng, class_eq, rollouts=250)
    np.savez_compressed(OUT / f"pool_{name}.npz", **pool)
    if name == "train":
        np.savez(OUT / "abstraction.npz", class_eq=class_eq, edges=bucket_edges(pool, N_BUCKETS))
    print(f"{name} pool of {n} deals built in {time.time() - t0:.0f}s")


def cmd_train(variant, iterations, batch=None):
    tree = BettingTree()
    train, test = load_deals("train"), load_deals("test")
    solver = HoldemCFR(tree, train, variant)
    pts = set(int(x) for x in np.unique(np.logspace(0, np.log10(iterations), 40).astype(int)))
    pts.add(iterations)  # float logspace can otherwise omit the final checkpoint
    log, t0 = [], time.time()
    rng = np.random.default_rng(0)
    for t in range(1, iterations + 1):
        idx = None if batch is None else rng.choice(train.n, batch, replace=False)
        solver.step(idx)
        if t in pts:
            avg = solver.average()
            log.append({"iter": t, "train": float(exploitability(tree, avg, train)),
                        "test": float(exploitability(tree, avg, test)), "seconds": round(time.time() - t0, 1)})
            print(f"  {variant} T={t:4d} train {log[-1]['train']:.4f}  held-out {log[-1]['test']:.4f}  ({log[-1]['seconds']}s)", flush=True)
    np.save(OUT / f"{variant}.npy", solver.average())
    (OUT / f"{variant}_log.json").write_text(json.dumps({"variant": variant, "iterations": iterations, "batch": batch, "log": log}))


def concat_deals(*deals):
    d = Deals.__new__(Deals)
    d.n, d.B = sum(x.n for x in deals), deals[0].B
    d.bk = [[np.concatenate([x.bk[p][s] for x in deals]) for s in range(4)] for p in (0, 1)]
    d.outcome = np.concatenate([x.outcome for x in deals])
    return d


def agent_tables(tree):
    tabs = baseline_tables(tree, N_BUCKETS)
    for name, f in (("CFR", "cfr"), ("CFR+", "cfr+"), ("DCFR", "dcfr")):
        tabs[name] = np.load(OUT / f"{f}.npy")
    return tabs


def cmd_tournament():
    tree = BettingTree()
    tabs = agent_tables(tree)
    test, test2 = load_deals("test"), load_deals("test2")
    deals = concat_deals(test, test2)
    heroes = ["DCFR", "CFR+", "CFR"]
    opponents = ["Random", "Always-Call", "Always-Raise", "TAG", "CFR+", "CFR"]
    matches = []
    for h in heroes:
        for o in opponents:
            if h == o:
                continue
            x, y = duplicate_scores(tree, tabs[h], tabs[o], deals)
            d = 0.5 * (x + y)
            se = d.std(ddof=1) / np.sqrt(len(d))
            matches.append({"hero": h, "villain": o, "chips": float(d.mean()), "ci95_chips": float(1.96 * se),
                            "bb100": float(d.mean() / 2 * 100), "ci95_bb100": float(1.96 * se / 2 * 100),
                            "variance_reduction": float(1 - d.var(ddof=1) / (0.25 * (x.var(ddof=1) + y.var(ddof=1)))),
                            "deals": int(len(d))})
            print(f"{h:5s} vs {o:12s}: {matches[-1]['bb100']:+8.2f} +/- {matches[-1]['ci95_bb100']:5.2f} bb/100", flush=True)
    names = list(tabs)
    matrix = {a: {b: float(exact_value(tree, tabs[a], tabs[b], deals)) for b in names} for a in names}
    explo = {}
    for h in heroes:
        in_sample = exploitability(tree, tabs[h], load_deals("train"))
        cf = [cross_fit_exploitability(tree, tabs[h], test, test2), cross_fit_exploitability(tree, tabs[h], test2, test)]
        explo[h] = {"train_in_sample": float(in_sample), "heldout_in_sample": float(exploitability(tree, tabs[h], deals)),
                    "cross_fit": [float(v) for v in cf]}
        print(h, explo[h])
    (OUT / "tournament.json").write_text(json.dumps({"deals": deals.n, "matches": matches, "matrix": matrix,
                                                      "exploitability": explo}, indent=1))


def cmd_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = json.loads((OUT / "tournament.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1, 1.25, 1]})
    ax = axes[0]
    for name, f, col in (("DCFR", "dcfr", "tab:purple"), ("CFR+", "cfr+", "tab:red"), ("CFR (alternating)", "cfr", "tab:blue")):
        L = json.loads((OUT / f"{f}_log.json").read_text())["log"]
        ax.plot([p["iter"] for p in L], [p["train"] for p in L], color=col, label=name)
    L = json.loads((OUT / "dcfr_log.json").read_text())["log"]
    ax.plot([p["iter"] for p in L], [p["test"] for p in L], ":", color="tab:purple", label="DCFR, held-out fitted/scored")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Iterations"); ax.set_ylabel("Bucket-response proxy (chips/hand)")
    ax.set_title("Convergence on the training pool"); ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1]
    opps = ["Random", "Always-Call", "Always-Raise", "TAG", "CFR+"]
    heroes = ["DCFR", "CFR+", "CFR"]
    cols = {"DCFR": "tab:purple", "CFR+": "tab:red", "CFR": "tab:blue"}
    width = 0.8 / len(heroes)
    for j, h in enumerate(heroes):
        xs, ys, es = [], [], []
        for i, o in enumerate(opps):
            m = next((m for m in T["matches"] if m["hero"] == h and m["villain"] == o), None)
            if m:
                xs.append(i + (j - 1) * width); ys.append(m["bb100"]); es.append(m["ci95_bb100"])
        ax.bar(xs, ys, width * 0.95, yerr=es, capsize=2, color=cols[h], label=h if h != "CFR" else "CFR (alternating)")
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(len(opps))); ax.set_xticklabels(opps)
    ax.set_ylabel("Hero winnings (bb / 100 hands)")
    ax.set_title(f"Expected-payoff pairs: {T['deals']:,} per bar, 95% CI")
    ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)

    ax = axes[2]
    names = list(T["matrix"]); mat = np.array([[T["matrix"][a][b] / 2 * 100 for b in names] for a in names])
    lim = np.abs(mat).max()
    im = ax.imshow(mat, cmap="RdBu", vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{mat[i, j]:+.0f}", ha="center", va="center", fontsize=6.5)
    ax.set_title("Round-robin (row's bb/100 vs column)"); fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(ROOT / "results" / "holdem_results.png", dpi=150, bbox_inches="tight")

    # strategy X-ray: what the DCFR agent does, by hand-strength bucket
    tree = BettingTree(); tab = np.load(OUT / "dcfr.npy")
    spots = [("Preflop, small blind to act", "0:"), ("Preflop, big blind facing a raise", "0:r"),
             ("Flop, big blind first to act", "1:ck/"), ("River, big blind first to act (check-check history)", "3:ck/kk/kk/")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), sharey=True)
    colors = ["#d9534f", "#4a90d9", "#2e9e6b"]
    for ax, (title, key) in zip(axes, spots):
        node = tree.by_key[key]; p = tab[node.idx]; bottom = np.zeros(N_BUCKETS)
        labels = {0: "fold", 1: "check/call", 2: "bet/raise"}
        for a in node.actions:
            ax.bar(range(N_BUCKETS), p[:, a], bottom=bottom, color=colors[a], label=labels[a]); bottom += p[:, a]
        ax.set_title(title, fontsize=9); ax.set_xlabel("hand-strength bucket (0 weakest, 9 strongest)")
    axes[0].set_ylabel("action probability"); axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(ROOT / "results" / "holdem_strategy.png", dpi=150, bbox_inches="tight")
    print("plots written")


def cmd_endtoend(n_pairs):
    """Duplicate matches on freshly dealt real cards, with the agent estimating its own buckets."""
    tree = BettingTree()
    tabs = agent_tables(tree)
    ab = np.load(OUT / "abstraction.npz")
    T = json.loads((OUT / "tournament.json").read_text())
    rng = np.random.default_rng(4242)
    out = []
    for opp in ("Random", "Always-Call", "Always-Raise", "TAG"):
        hero = TableAgent(tree, tabs["DCFR"], ab["edges"], ab["class_eq"], rng)
        vill = TableAgent(tree, tabs[opp], ab["edges"], ab["class_eq"], rng)
        cards = sample_deals(n_pairs, rng)
        t0, d = time.time(), np.empty(n_pairs)
        for k in range(n_pairs):
            c = cards[k]
            x = play_with_agents(c, hero, vill)
            y = -play_with_agents(c, vill, hero)
            d[k] = 0.5 * (x + y)
        se = d.std(ddof=1) / np.sqrt(n_pairs)
        pred = next(m for m in T["matches"] if m["hero"] == "DCFR" and m["villain"] == opp)
        out.append({"villain": opp, "pairs": n_pairs, "bb100": float(d.mean() / 2 * 100), "ci95_bb100": float(1.96 * se / 2 * 100),
                    "pool_bb100": pred["bb100"], "pool_ci95_bb100": pred["ci95_bb100"]})
        print(f"DCFR vs {opp:12s}: real cards {out[-1]['bb100']:+7.2f} +/- {out[-1]['ci95_bb100']:5.2f}   pool estimate {pred['bb100']:+7.2f} +/- {pred['ci95_bb100']:.2f}   ({time.time() - t0:.0f}s)", flush=True)
    (OUT / "endtoend.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pool":
        cmd_pool(sys.argv[2], int(sys.argv[3]))
    elif cmd == "train":
        cmd_train(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else None)
    elif cmd == "tournament":
        cmd_tournament()
    elif cmd == "plot":
        cmd_plot()
    elif cmd == "endtoend":
        cmd_endtoend(int(sys.argv[2]))
