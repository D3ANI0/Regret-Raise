"""
Week 4: duplicate-deal tournament on Leduc Hold'em.

  python src/run_week4.py

Needs the Deep CFR policies saved by run_week3.py (results/week3/policies/deepcfr_s*.npy).
Writes results/week4/tournament.json, results/week4_summary.md, results/week4_tournament.png.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arena import duplicate_match, exact_match_value          # noqa: E402
from baselines import PolicyAgent, baseline_policies          # noqa: E402
from cfr import TabularCFR                                    # noqa: E402
from games import Leduc                                       # noqa: E402
from tree import build_tree, exploitability                   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "week4"
NUM_DEALS = 20_000                       # duplicate pairs per match = 40,000 hands


def main():
    game = Leduc()
    tree = build_tree(game)

    agents = dict(baseline_policies(tree))
    solver = TabularCFR(tree, "cfr+")
    for _ in range(3000):
        solver.step()
    agents["CFR+"] = solver.average_policy()
    for f in sorted((ROOT / "results" / "week3" / "policies").glob("deepcfr_s*.npy")):
        agents[f"Deep CFR (seed {f.stem[-1]})"] = np.load(f)

    expl = {n: float(exploitability(tree, p)) for n, p in agents.items()}
    names = list(agents)
    exact = {a: {b: float(exact_match_value(tree, agents[a], agents[b])) for b in names} for a in names}

    heroes = [n for n in names if n.startswith("Deep CFR")] + ["CFR+"]
    opponents = ["Random", "Always-Call", "Always-Raise", "TAG", "CFR+"]
    matches, t0 = [], time.time()
    for h in heroes:
        for o in opponents:
            if h == o:
                continue
            seed = 1000 + 17 * len(matches)
            r = duplicate_match(game, PolicyAgent(tree, agents[h]), PolicyAgent(tree, agents[o]),
                                NUM_DEALS, seed)
            r.update(hero=h, villain=o, exact=exact[h][o], seed=seed)
            matches.append(r)
            print(f"{h:18s} vs {o:12s}: {r['mean']:+.4f} +/- {r['ci95']:.4f}   exact {r['exact']:+.4f}", flush=True)
    print(f"{len(matches)} matches x {2 * NUM_DEALS:,} hands in {time.time() - t0:.0f}s")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tournament.json").write_text(json.dumps(
        {"num_deals": NUM_DEALS, "exploitability": expl, "exact": exact, "matches": matches}, indent=1))
    summarize(names, expl, exact, matches, opponents, heroes)
    plot(names, exact, matches, opponents, heroes)


def summarize(names, expl, exact, matches, opponents, heroes):
    rows = ["| Hero | Exploitability | " + " | ".join(f"vs {o}" for o in opponents) + " |",
            "|---|---|" + "---|" * len(opponents)]
    for h in heroes:
        cells = []
        for o in opponents:
            m = next((x for x in matches if x["hero"] == h and x["villain"] == o), None)
            cells.append("n/a" if m is None else f"{m['mean']:+.3f} ± {m['ci95']:.3f}")
        rows.append(f"| {h} | {expl[h]:.3g} | " + " | ".join(cells) + " |")
    inside = [abs(m["mean"] - m["exact"]) <= m["ci95"] for m in matches]
    vr = [m["variance_reduction"] for m in matches]
    rows += ["", f"Chips per hand (ante = 1 chip), {matches[0]['num_deals'] * 2:,} hands per cell, 95% CI.",
             f"Sampled result inside its own 95% CI of the exact value: {sum(inside)}/{len(inside)} matches "
             f"(about 95% expected).",
             f"Variance reduction from duplicate deals: {100 * min(vr):.0f}% - {100 * max(vr):.0f}% "
             f"(median {100 * float(np.median(vr)):.0f}%)."]
    (ROOT / "results" / "week4_summary.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


def plot(names, exact, matches, opponents, heroes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    colors = {"Deep CFR (seed 0)": "#6baed6", "Deep CFR (seed 1)": "#3182bd",
              "Deep CFR (seed 2)": "#08519c", "CFR+": "#d62728"}
    width = 0.8 / len(heroes)
    for j, h in enumerate(heroes):
        xs, ys, es, ex = [], [], [], []
        for i, o in enumerate(opponents):
            m = next((x for x in matches if x["hero"] == h and x["villain"] == o), None)
            if m:
                xs.append(i + (j - (len(heroes) - 1) / 2) * width)
                ys.append(m["mean"]); es.append(m["ci95"]); ex.append(m["exact"])
        ax.bar(xs, ys, width * 0.95, yerr=es, capsize=2, color=colors.get(h, "gray"), label=h)
        ax.scatter(xs, ex, marker="D", color="k", s=14, zorder=3,
                   label="exact value" if j == 0 else None)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(opponents)))
    ax.set_xticklabels(opponents)
    ax.set_ylabel("Hero winnings (chips / hand)")
    ax.set_title(f"Duplicate-deal tournament, {matches[0]['num_deals'] * 2:,} hands per bar, 95% CI")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1]
    mat = np.array([[exact[a][b] for b in names] for a in names])
    lim = np.abs(mat).max()
    im = ax.imshow(mat, cmap="RdBu", vmin=-lim, vmax=lim)
    short = [n.replace("Deep CFR (seed ", "DCFR s").replace(")", "") for n in names]
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(short, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(short, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=6.5)
    ax.set_title("Exact round-robin (row's winnings vs column)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "week4_tournament.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
