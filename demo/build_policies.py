"""
Builds the playable demo:  demo/policies.json  and the single-file  demo/index.html.

  python demo/build_policies.py

Policies: the CFR+ equilibrium (retrained here, 3,000 iterations), the Deep CFR network policy
saved by run_week3.py (seed 2, the lowest-exploitability seed), and four rule-based bots.
The page inlines engine.js (game rules) and the policy tables, so it needs no server.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from arena import exact_match_value                      # noqa: E402
from baselines import baseline_policies                  # noqa: E402
from cfr import TabularCFR                               # noqa: E402
from games import Leduc                                  # noqa: E402
from tree import build_tree, exploitability             # noqa: E402

DEEP_POLICY = ROOT / "results" / "week3" / "policies" / "deepcfr_s2.npy"


def policy_table(tree, flat):
    """flat policy -> {infoset key: [P(fold), P(call/check), P(raise/bet)]}"""
    table = {}
    for i, (_, key) in enumerate(tree.info_keys):
        probs = [0.0, 0.0, 0.0]
        for k, a in enumerate(tree.info_actions[i]):
            probs[a] = round(float(flat[tree.info_offset[i] + k]), 5)
        assert key not in table, f"infoset key {key} is not unique across players"
        table[key] = probs
    return table


def main():
    tree = build_tree(Leduc())
    solver = TabularCFR(tree, "cfr+")
    for _ in range(3000):
        solver.step()
    bots = baseline_policies(tree)
    flat = {
        "CFR+": solver.average_policy(),
        "DeepCFR": np.load(DEEP_POLICY),
        "TAG": bots["TAG"],
        "AlwaysRaise": bots["Always-Raise"],
        "AlwaysCall": bots["Always-Call"],
        "Random": bots["Random"],
    }
    meta = {
        "CFR+": ("Equilibrium (CFR+)",
                 "Near-Nash strategy from 3,000 CFR+ iterations. Against it, nobody can win more than a tiny "
                 "fraction of a chip per hand in the long run."),
        "DeepCFR": ("Neural network (Deep CFR)",
                    "A policy learned by neural networks through self-play. Strong, but a perfect opponent "
                    "could still beat it by a measurable margin."),
        "TAG": ("Tight-aggressive bot",
                "Rule-based: raises strong hands, calls with medium ones, folds weak ones to a bet."),
        "AlwaysRaise": ("Always-Raise bot", "Raises whenever it can. Very exploitable: try calling down with good hands."),
        "AlwaysCall": ("Always-Call bot", "Never folds and never raises, so bluffing against it is pointless."),
        "Random": ("Random bot", "Picks uniformly among its legal moves."),
    }
    opponents = []
    for pid, (label, desc) in meta.items():
        opponents.append({
            "id": pid, "label": label, "desc": desc,
            "exploitability": float(exploitability(tree, flat[pid])),
            "edge": float(exact_match_value(tree, flat["CFR+"], flat[pid])),   # equilibrium player's edge
        })
    data = {
        "policies": {pid: policy_table(tree, f) for pid, f in flat.items()},
        "opponents": opponents,
        "check_pairs": [["CFR+", "TAG"], ["CFR+", "Random"], ["DeepCFR", "CFR+"],
                        ["TAG", "AlwaysRaise"], ["DeepCFR", "AlwaysCall"]],
    }
    (HERE / "policies.json").write_text(json.dumps(data, separators=(",", ":")))

    template = (HERE / "template.html").read_text()
    html = (template
            .replace("/*ENGINE*/", (HERE / "engine.js").read_text())
            .replace("/*DATA*/", "const DATA = " + json.dumps(
                {"policies": data["policies"], "opponents": opponents}, separators=(",", ":")) + ";"))
    (HERE / "index.html").write_text(html)
    print(f"wrote policies.json ({(HERE / 'policies.json').stat().st_size / 1024:.0f} KB) and "
          f"index.html ({(HERE / 'index.html').stat().st_size / 1024:.0f} KB)")
    for o in opponents:
        print(f"  {o['id']:12s} exploitability {o['exploitability']:.5f}   equilibrium edge {o['edge']:+.4f}")


if __name__ == "__main__":
    main()
