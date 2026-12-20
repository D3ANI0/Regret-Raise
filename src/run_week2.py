"""
Week 2 experiments: CFR variants and external-sampling MCCFR on Leduc Hold'em.

  python src/run_week2.py run  <name> <iterations> [seed]    # one run -> results/week2/<name>_s<seed>.json
  python src/run_week2.py plot                               # figure + summary table from saved runs

names: cfr_sim  cfr_alt  cfr_plus  lcfr  dcfr  mccfr  mccfr_linear
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfr import TabularCFR                                   # noqa: E402
from games import Leduc                                      # noqa: E402
from mccfr import ExternalSamplingMCCFR                      # noqa: E402
from tree import build_tree, exploitability, expected_value  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "week2"

LABELS = {
    "cfr_sim": "CFR (simultaneous)",
    "cfr_alt": "CFR (alternating)",
    "cfr_plus": "CFR+",
    "lcfr": "Linear CFR",
    "dcfr": "DCFR (1.5, 0, 2)",
    "mccfr": "ES-MCCFR",
    "mccfr_linear": "ES-MCCFR (linear weights)",
}
STYLE = {
    "cfr_sim": ("tab:gray", "--"), "cfr_alt": ("tab:blue", "-"),
    "cfr_plus": ("tab:red", "-"), "lcfr": ("tab:green", "-"),
    "dcfr": ("tab:purple", "-"), "mccfr": ("tab:orange", "-"),
    "mccfr_linear": ("tab:brown", "-"),
}


def make_solver(name, tree, seed):
    if name == "cfr_sim":
        return TabularCFR(tree, "cfr", alternating=False)
    if name == "cfr_alt":
        return TabularCFR(tree, "cfr", alternating=True)
    if name == "cfr_plus":
        return TabularCFR(tree, "cfr+")
    if name == "lcfr":
        return TabularCFR(tree, "lcfr", alternating=True)
    if name == "dcfr":
        return TabularCFR(tree, "dcfr", alpha=1.5, beta=0.0, gamma=2.0, alternating=True)
    if name == "mccfr":
        return ExternalSamplingMCCFR(Leduc(), "uniform", seed)
    if name == "mccfr_linear":
        return ExternalSamplingMCCFR(Leduc(), "linear", seed)
    raise ValueError(name)


def run(name, iters, seed=0):
    if iters < 1:
        raise ValueError("Iterations must be positive.")
    tree = build_tree(Leduc())
    solver = make_solver(name, tree, seed)
    is_mc = name.startswith("mccfr")
    get_policy = (lambda: solver.average_policy(tree)) if is_mc else solver.average_policy
    pts = set(int(x) for x in np.unique(np.logspace(0, np.log10(iters), 120).astype(int)))
    pts.add(iters)  # include the final iteration despite floating-point logspace rounding
    log = []
    for t in range(1, iters + 1):
        solver.step()
        if t in pts:
            log.append({"iter": t, "nodes": int(solver.nodes_touched),
                        "expl": float(exploitability(tree, get_policy()))})
    value = float(expected_value(tree, get_policy()))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}_s{seed}.json"
    path.write_text(json.dumps({"name": name, "seed": seed, "iters": iters,
                                "value_p0": value, "log": log}))
    print(f"{name} seed={seed}: final exploitability {log[-1]['expl']:.3e}, value {value:+.5f} -> {path.name}")


def _load():
    runs = {}
    for f in sorted(OUT.glob("*.json")):
        d = json.loads(f.read_text())
        runs.setdefault(d["name"], []).append(d)
    return runs


def _curve(runs, key):
    """Median and min/max across seeds on the shared logged iterations."""
    xs = np.array([p[key] for p in runs[0]["log"]], float)
    ys = np.array([[p["expl"] for p in r["log"]] for r in runs])
    return xs, np.median(ys, 0), ys.min(0), ys.max(0)


def _first_below(xs, ys, thr):
    hit = np.where(ys <= thr)[0]
    return xs[hit[0]] if len(hit) else None


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = _load()
    order = [n for n in LABELS if n in runs]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, key, xlabel in ((axes[0], "iter", "Iterations T"),
                            (axes[1], "nodes", "Game-tree nodes touched")):
        for n in order:
            xs, med, lo, hi = _curve(runs[n], key)
            c, ls = STYLE[n]
            ax.loglog(xs, med, ls, color=c, lw=1.6, label=LABELS[n])
            if len(runs[n]) > 1:
                ax.fill_between(xs, lo, hi, color=c, alpha=0.18, lw=0)
        ax.axhline(1e-3, color="k", ls=":", lw=1)
        ax.set_xlabel(xlabel)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("Exploitability (chips/hand)")
    axes[0].set_title("Per iteration")
    axes[1].set_title("Per unit of computation")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.suptitle("Leduc Hold'em: CFR variants vs external-sampling MCCFR", y=1.0)
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT.parent / "week2_leduc_convergence.png", dpi=150, bbox_inches="tight")

    rows = ["| Algorithm | Final exploitability | Final iterations | Nodes to reach 1e-2 | Nodes to reach 1e-3 | P0 value |",
            "|---|---|---|---|---|---|"]
    for n in order:
        xs_n, med, _, _ = _curve(runs[n], "nodes")
        xs_i, _, _, _ = _curve(runs[n], "iter")
        f = lambda thr: (lambda v: f"{v:.1e}" if v is not None else "not reached")(_first_below(xs_n, med, thr))
        val = np.median([r["value_p0"] for r in runs[n]])
        rows.append(f"| {LABELS[n]} | {med[-1]:.1e} | {int(xs_i[-1]):,} | {f(1e-2)} | {f(1e-3)} | {val:+.4f} |")
    table = "\n".join(rows)
    (OUT.parent / "week2_summary.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    elif sys.argv[1] == "plot":
        plot()
