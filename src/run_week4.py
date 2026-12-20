"""
Week 4: duplicate-deal tournament on Leduc Hold'em.

  python src/run_week4.py

Needs the Deep CFR policies saved by run_week3.py (results/week3/policies/deepcfr_s*.npy).
Writes results/week4/tournament.json, results/week4_summary.md, results/week4_tournament.png.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arena import duplicate_match, exact_match_value          # noqa: E402
from baselines import PolicyAgent, baseline_policies, validate_policy  # noqa: E402
from cfr import TabularCFR                                    # noqa: E402
from games import Leduc                                       # noqa: E402
from tree import build_tree, exploitability                   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
POLICY_DIR = RESULTS / "week3" / "policies"
NUM_DEALS = 20_000  # duplicate pairs per match = 40,000 hands


def load_deep_policies(tree, policy_dir):
    """Load published Deep CFR policies by numeric seed, rejecting invalid inputs."""
    seeds = {}
    for path in Path(policy_dir).glob("deepcfr_s*.npy"):
        match = re.fullmatch(r"deepcfr_s([0-9]+)", path.stem)
        if not match:
            raise ValueError(f"Invalid Deep CFR policy filename: {path.name}")
        seed = int(match.group(1))
        if seed in seeds:
            raise ValueError(f"Duplicate Deep CFR seed {seed} in {policy_dir}")
        try:
            seeds[seed] = validate_policy(tree, np.load(path, allow_pickle=False))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid policy {path}: {exc}") from exc
    if not seeds:
        raise ValueError(
            f"No Deep CFR policies found in {policy_dir}. "
            "Run python src/run_week3.py run deepcfr 0 (and seeds 1, 2) first."
        )
    return {f"Deep CFR (seed {seed})": seeds[seed] for seed in sorted(seeds)}


def main(deals=NUM_DEALS, cfr_iters=3000, seed_base=1000,
         policy_dir=POLICY_DIR, out_dir=RESULTS):
    if deals < 2 or cfr_iters < 1:
        raise ValueError("Use at least 2 duplicate deals and 1 CFR+ iteration.")
    out_dir = Path(out_dir)
    out = out_dir / "week4"
    game = Leduc()
    tree = build_tree(game)

    deep_policies = load_deep_policies(tree, policy_dir)
    agents = dict(baseline_policies(tree))
    solver = TabularCFR(tree, "cfr+")
    for _ in range(cfr_iters):
        solver.step()
    agents["CFR+"] = solver.average_policy()
    agents.update(deep_policies)

    expl = {n: float(exploitability(tree, p)) for n, p in agents.items()}
    names = list(agents)
    exact = {a: {b: float(exact_match_value(tree, agents[a], agents[b])) for b in names} for a in names}

    heroes = [n for n in names if n.startswith("Deep CFR")] + ["CFR+"]
    opponents = ["Random", "Always-Call", "Always-Raise", "TAG", "CFR+"]
    matches, t0 = [], time.perf_counter()
    for h in heroes:
        for o in opponents:
            if h == o:
                continue
            seed = seed_base + 17 * len(matches)
            r = duplicate_match(game, PolicyAgent(tree, agents[h]), PolicyAgent(tree, agents[o]),
                                deals, seed)
            r.update(hero=h, villain=o, exact=exact[h][o], seed=seed)
            matches.append(r)
            print(f"{h:18s} vs {o:12s}: {r['mean']:+.4f} +/- {r['ci95']:.4f}   exact {r['exact']:+.4f}", flush=True)
    print(f"{len(matches)} matches x {2 * deals:,} hands in {time.perf_counter() - t0:.0f}s")

    out.mkdir(parents=True, exist_ok=True)
    record = {
        "num_deals": deals,
        "cfr_iterations": cfr_iters,
        "seed_base": seed_base,
        "exploitability": expl,
        "exact": exact,
        "matches": matches,
    }
    (out / "tournament.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    summarize(expl, matches, opponents, heroes, out_dir)
    plot(names, exact, matches, opponents, heroes, out_dir)
    return record


def summarize(expl, matches, opponents, heroes, out_dir=RESULTS):
    rows = ["# Week 4 — duplicate-deal tournament", "",
            "| Hero | Exploitability | " + " | ".join(f"vs {o}" for o in opponents) + " |",
            "|---|---|" + "---|" * len(opponents)]
    for h in heroes:
        cells = []
        for o in opponents:
            m = next((x for x in matches if x["hero"] == h and x["villain"] == o), None)
            cells.append("n/a" if m is None else f"{m['mean']:+.3f} ± {m['ci95']:.3f}")
        rows.append(f"| {h} | {expl[h]:.3g} | " + " | ".join(cells) + " |")
    inside = [abs(m["mean"] - m["exact"]) <= m["ci95"] for m in matches]
    vr = [m["variance_reduction"] for m in matches if m["variance_reduction"] is not None]
    rows += ["", f"Chips per hand (ante = 1 chip); {matches[0]['num_deals'] * 2:,} hands per cell.",
             "Matchup cells report sampled mean ± 95% confidence interval half-width.",
             f"Exact matchup value inside sampled 95% CI: {sum(inside)}/{len(inside)} matches."]
    if vr:
        rows.append(f"Duplicate-deal variance reduction: {100 * min(vr):.0f}% – {100 * max(vr):.0f}% "
                    f"(median {100 * float(np.median(vr)):.0f}%).")
    else:
        rows.append("Variance reduction undefined (zero independent-deal variance).")
    (Path(out_dir) / "week4_summary.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


def plot(names, exact, matches, opponents, heroes, out_dir=RESULTS):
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
    lim = max(float(np.abs(mat).max()), 1e-12)
    im = ax.imshow(mat, cmap="RdBu", vmin=-lim, vmax=lim)
    short = [n.replace("Deep CFR (seed ", "Deep CFR s").replace(")", "") for n in names]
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
    fig.savefig(Path(out_dir) / "week4_tournament.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deals", type=int, default=NUM_DEALS, help="duplicate pairs per matchup")
    parser.add_argument("--cfr-iters", type=int, default=3000, help="CFR+ reference iterations")
    parser.add_argument("--seed-base", type=int, default=1000, help="first tournament RNG seed")
    parser.add_argument("--policy-dir", type=Path, default=POLICY_DIR, help="Week 3 policy directory")
    parser.add_argument("--out-dir", type=Path, default=RESULTS, help="results output directory")
    args = parser.parse_args()
    try:
        main(args.deals, args.cfr_iters, args.seed_base, args.policy_dir, args.out_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    cli()
