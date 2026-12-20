"""
Week 3 experiments: Deep CFR on Leduc Hold'em.

  python src/run_week3.py run  <name> [seed]     # -> results/week3/<name>_s<seed>.json
  python src/run_week3.py plot                   # figure + summary table

names:  deepcfr (main, T=120)            oracle (perfect approximator, T=120)
        abl_scratch abl_k250 abl_buf20k abl_res abl_steps1000   (ablations, T=40)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deepcfr import Config, DeepCFR, OracleDeepCFR  # noqa: E402
from games import Leduc                             # noqa: E402
from tree import build_tree                         # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "week3"
CHECKPOINTS = [1, 2, 4, 7, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120]

CONFIGS = {
    "deepcfr":     dict(iterations=120, warm_start=True),
    "oracle":      dict(iterations=120),
    "abl_scratch": dict(iterations=40, warm_start=False),
    "abl_k250":    dict(iterations=40, warm_start=True, traversals=250),
    "abl_buf20k":  dict(iterations=40, warm_start=True, adv_cap=20_000, strat_cap=60_000),
    "abl_res":     dict(iterations=40, warm_start=True, arch="res"),
    "abl_steps1000": dict(iterations=40, warm_start=True, adv_steps=1000),
}
LABELS = {
    "deepcfr": "Deep CFR (warm start, MLP 64)", "oracle": "Perfect approximator (reference)",
    "abl_scratch": "retrain from scratch each iteration", "abl_k250": "K = 250 traversals",
    "abl_buf20k": "small buffers (20k / 60k)", "abl_res": "LayerNorm residual net",
    "abl_steps1000": "1,000 Adam steps / iteration",
}


def run(name, seed=0):
    game = Leduc()
    tree = build_tree(game)
    kw = dict(CONFIGS[name])
    cfg = Config(**kw)
    cls = OracleDeepCFR if name == "oracle" else DeepCFR
    solver = cls(game, tree, cfg, seed)
    log, t0 = [], time.time()
    for t in range(1, cfg.iterations + 1):
        solver.step()
        if t in CHECKPOINTS or t == cfg.iterations:
            expl, sloss = solver.evaluate()
            log.append({"iter": t, "nodes": int(solver.nodes_touched), "expl": float(expl),
                        "strategy_loss": float(sloss),
                        "adv_loss": [float(x) for x in solver.adv_loss],
                        "seconds": round(time.time() - t0, 1)})
            print(f"  {name} s{seed} T={t:4d} nodes={solver.nodes_touched:.2e} expl={expl:.4f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "policies").mkdir(exist_ok=True)
    np.save(OUT / "policies" / f"{name}_s{seed}.npy", solver.last_policy)   # final policy, used by Week 4
    (OUT / f"{name}_s{seed}.json").write_text(json.dumps({"name": name, "seed": seed, "config": kw, "log": log}))


def _load():
    runs = {}
    for f in sorted(OUT.glob("*.json")):
        d = json.loads(f.read_text())
        runs.setdefault(d["name"], []).append(d)
    return runs


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = _load()
    w2 = ROOT / "results" / "week2"
    tab = {}
    for n, lab, col in (("mccfr_linear", "Tabular ES-MCCFR (linear)", "tab:brown"),
                        ("cfr_plus", "Tabular CFR+ (full traversal)", "tab:red")):
        fs = sorted(w2.glob(f"{n}_s*.json"))
        if fs:
            tab[n] = (lab, col, [json.loads(f.read_text())["log"] for f in fs])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    for n, (lab, col, logs) in tab.items():
        xs = np.array([p["nodes"] for p in logs[0]], float)
        ys = np.median([[p["expl"] for p in L] for L in logs], 0)
        ax.loglog(xs, ys, color=col, lw=1.4, label=lab)
    for n, col, mk in (("oracle", "tab:gray", "--"), ("deepcfr", "tab:blue", "-")):
        if n in runs:
            xs = np.array([p["nodes"] for p in runs[n][0]["log"]], float)
            ys = np.array([[p["expl"] for p in r["log"]] for r in runs[n]])
            ax.loglog(xs, np.median(ys, 0), mk, color=col, lw=2, marker="o", ms=4, label=LABELS[n])
            if len(runs[n]) > 1:
                ax.fill_between(xs, ys.min(0), ys.max(0), color=col, alpha=0.2, lw=0)
    ax.set_xlim(left=1e4)
    ax.set_xlabel("Game-tree nodes touched (sampling traversals only)")
    ax.set_ylabel("Exploitability (chips/hand)")
    ax.set_title("Deep CFR vs tabular solvers on Leduc")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ablations = [n for n in CONFIGS if n.startswith("abl_") and n in runs]
    base = runs.get("deepcfr")
    if base:
        b40 = [next(p["expl"] for p in r["log"] if p["iter"] == 40) for r in base if r["seed"] == 0]
        if b40:
            ax.axhline(b40[0], color="tab:blue", lw=2, label="main config (seed 0)")
    for i, n in enumerate(ablations):
        v = runs[n][0]["log"][-1]["expl"]
        ax.bar(i, v, color="tab:orange")
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(ablations)))
    ax.set_xticklabels([LABELS[n] for n in ablations], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Exploitability at T = 40")
    ax.set_title("Ablations (single seed, T = 40)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT.parent / "week3_deepcfr.png", dpi=150, bbox_inches="tight")

    rows = ["| Run | T | Seeds | Exploitability (median) | Min-max | Nodes touched |", "|---|---|---|---|---|---|"]
    for n in ["deepcfr", "oracle"] + ablations:
        if n not in runs:
            continue
        fin = [r["log"][-1] for r in runs[n]]
        e = np.array([f["expl"] for f in fin])
        rows.append(f"| {LABELS[n]} | {fin[0]['iter']} | {len(fin)} | {np.median(e):.3f} | "
                    f"{e.min():.3f}-{e.max():.3f} | {fin[0]['nodes']:.1e} |")
    (OUT.parent / "week3_summary.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    else:
        plot()
